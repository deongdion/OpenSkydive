from __future__ import annotations

import asyncio
import io

import aiohttp
import pytest
from harness import REGION, TOKEN, ScriptedGuardian, ScriptedModel, acts, says
from PIL import Image

from openskydive.client.activity import UserAction
from openskydive.client.connection import ConnectionState
from openskydive.protocol.commands import (
    ButtonDown,
    Click,
    Drag,
    HoldKey,
    MouseButton,
    Move,
    Point,
    PressKey,
    ReadCursor,
    Scroll,
    TypeText,
    Wait,
)
from openskydive.protocol.geometry import Rect
from openskydive.protocol.keys import Modifier
from openskydive.protocol.messages import ErrorCode, Platform, TurnOutcome
from openskydive.protocol.video import BinaryKind, FrameMessage
from openskydive.server.agent import Agent, Request
from openskydive.server.model.base import InvalidAction, Perform, Step, TakeScreenshot, Verdict, ZoomIn
from openskydive.server.remote import DesktopError
from openskydive.server.store import EventKind

LOOK = acts(TakeScreenshot("look"))


def do(call_id: str, command: object, text: str = "") -> Perform:
    return Perform(call_id, Step(command, text))  # type: ignore[arg-type]


async def test_look_act_and_answer(start) -> None:
    text = "안녕, world! 🙂\nsecond\tline"
    system = await start(
        LOOK,
        acts(
            do("a", Click(at=Point(x=10, y=20), count=2)),
            do("b", TypeText(), text),
            do("c", PressKey(chord="ctrl+s")),
            do("d", ReadCursor()),
            TakeScreenshot("e"),
        ),
        says("done"),
    )
    assert await system.ask("save it") is TurnOutcome.COMPLETED

    assert system.model.requests == ["save it"]
    look, acted = system.model.results
    with Image.open(io.BytesIO(look[0].png)) as image:
        assert image.size == (REGION.width, REGION.height)
        red, green, blue = image.getpixel((100, 100))
        assert max(abs(red - 200), abs(green - 60), abs(blue - 30)) <= 4
    assert [r.call_id for r in acted] == ["a", "b", "c", "d", "e"]
    assert not any(r.failed for r in acted)
    assert acted[3].text == "X=10,Y=20"

    at = (REGION.left + 10, REGION.top + 20)
    buttons = [e for e in system.input.events if e[0] in ("down", "up")]
    left = MouseButton.LEFT
    assert buttons == [("down", left, 1, at), ("up", left, 1, at), ("down", left, 2, at), ("up", left, 2, at)]
    # Line breaks and tabs are pressed as keys, the rest is typed.
    assert system.input.typed == text.replace("\n", "").replace("\t", "")
    assert system.view.texts == [("done", True)]
    # The person can follow each screenshot and command.
    shots = [line for line in system.view.activity if line.startswith("Screenshot ")]
    assert len(shots) == 2 and f"{REGION.width}x{REGION.height}" in shots[0]
    assert "Left double-click at (10, 20): succeeded" in system.view.activity
    assert any(line.startswith("Type '안녕, world!") for line in system.view.activity)
    assert "Press ctrl+s: succeeded" in system.view.activity
    assert system.view.states[-1] is ConnectionState.READY


@pytest.mark.parametrize("tag", [1, 2, 5], ids=["bt709", "unlabelled", "bt601"])
async def test_colours_do_not_depend_on_the_capture_method(start, tag: int) -> None:
    """Desktop duplication labels its pictures with a colour standard, other methods do not."""
    system = await start(LOOK, says("ok"))
    system.screen.color = color = (0x20, 0x40, 0xC0)
    grab = system.screen.grab

    def labelled() -> object:
        captured = grab()
        captured.image.colorspace = tag
        return captured

    system.screen.grab = labelled
    await system.ask("go")
    with Image.open(io.BytesIO(system.model.results[0][0].png)) as image:
        assert max(abs(a - b) for a, b in zip(image.getpixel((9, 9)), color, strict=True)) <= 3


async def test_screenshot_after_an_action_shows_its_effect(start) -> None:
    system = await start(LOOK, acts(do("a", Click(at=Point(x=1, y=1))), TakeScreenshot("b")), says("ok"))

    def repaint(event: tuple[object, ...]) -> None:
        if event[0] == "up":
            system.screen.color = (10, 200, 90)

    system.input.on_event = repaint
    assert await system.ask("go") is TurnOutcome.COMPLETED
    with Image.open(io.BytesIO(system.model.results[1][1].png)) as image:
        red, green, _ = image.getpixel((5, 5))
        assert red < 30 < 180 < green


async def test_the_safety_check_sees_the_effect_of_the_last_action(start) -> None:
    guardian = ScriptedGuardian([Verdict(True, "", "")] * 2)
    click = Click(at=Point(x=1, y=1))
    system = await start(LOOK, acts(do("a", click)), acts(do("b", click)), says("ok"), guardian=guardian)

    def repaint(event: tuple[object, ...]) -> None:
        if event[0] == "up":
            system.screen.color = (10, 200, 90)

    system.input.on_event = repaint
    assert await system.ask("go") is TurnOutcome.COMPLETED
    with Image.open(io.BytesIO(guardian.questions[1].screenshot.png)) as image:
        red, green, _ = image.getpixel((5, 5))
        assert red < 30 < 180 < green


async def test_the_safety_check_sees_where_a_click_lands(start) -> None:
    guardian = ScriptedGuardian([Verdict(True, "", "")])
    system = await start(LOOK, acts(do("a", Click(at=Point(x=200, y=100)))), says("ok"), guardian=guardian)
    await system.ask("go")
    with Image.open(io.BytesIO(guardian.questions[0].screenshot.png)) as image:
        assert image.getpixel((216, 100)) == (255, 0, 255)
        assert max(abs(a - b) for a, b in zip(image.getpixel((200, 100)), (200, 60, 30), strict=True)) <= 4


async def test_user_input_interrupts_and_the_rest_is_not_run(start) -> None:
    system = await start(
        LOOK,
        acts(
            do("a", HoldKey(chord="ctrl+a", duration_ms=5_000)),
            do("b", PressKey(chord="x")),
            TakeScreenshot("c"),
        ),
        says("ok"),
    )

    def person(event: tuple[object, ...]) -> None:
        if event == ("key", 1, True):
            system.user_does(UserAction.KEY)

    system.input.on_event = person
    assert await system.ask("go") is TurnOutcome.COMPLETED
    results = system.model.results[1]
    assert [r.failed for r in results] == [True, True, True]
    assert "interrupted (user_input)" in results[0].text
    assert results[1].text.startswith("Not executed")
    # Both keys were let go, and the second command pressed nothing.
    assert system.input.events == [("key", 0, True), ("key", 1, True), ("key", 1, False), ("key", 0, False)]


async def test_moving_the_mouse_does_not_interrupt_typing_but_makes_clicks_stale(start) -> None:
    system = await start(
        LOOK,
        acts(do("a", TypeText(), "abcdefgh")),
        acts(do("b", Click(at=Point(x=5, y=5)))),
        acts(TakeScreenshot("c"), do("d", Click(at=Point(x=5, y=5)))),
        says("ok"),
    )

    def person(event: tuple[object, ...]) -> None:
        if event == ("text", "abcd"):
            system.user_does(UserAction.POINTER_MOVE)

    system.input.on_event = person
    assert await system.ask("go") is TurnOutcome.COMPLETED
    _, typed, stale, fresh = system.model.results
    assert not typed[0].failed
    assert system.input.typed == "abcdefgh"
    assert "stale_context" in stale[0].text
    assert [r.failed for r in fresh] == [False, False]


async def test_drag_is_released_when_the_user_moves_the_mouse(start) -> None:
    system = await start(
        LOOK, acts(do("a", Drag(start=Point(x=5, y=5), end=Point(x=600, y=300)))), says("ok")
    )
    moved = False

    def person(event: tuple[object, ...]) -> None:
        nonlocal moved
        held = any(e[0] == "down" for e in system.input.events)
        if event[0] == "move" and held and not moved:
            moved = True
            system.user_does(UserAction.POINTER_MOVE)

    system.input.on_event = person
    await system.ask("go")
    assert "user_input" in system.model.results[1][0].text
    assert [e[0] for e in system.input.events] == ["down", "up"]


async def test_held_button_is_released_when_the_user_acts_between_commands(start) -> None:
    system = await start(LOOK, acts(do("a", ButtonDown())), LOOK, says("ok"))
    system.model.gate = asyncio.Event()
    system.model.gate.set()

    def pause(event: tuple[object, ...]) -> None:
        if event[0] == "down":
            system.model.gate.clear()

    system.input.on_event = pause
    system.client.request("go")
    while not system.input.events:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    system.user_does(UserAction.POINTER_MOVE)
    await asyncio.sleep(0.05)
    assert [e[0] for e in system.input.events] == ["down", "up"]
    system.model.gate.set()
    assert await system.outcome() is TurnOutcome.COMPLETED


async def test_model_cannot_use_the_client_window(start) -> None:
    system = await start(
        LOOK,
        acts(do("a", Click(at=Point(x=50, y=50)))),
        acts(do("b", TypeText(), "yes\n")),
        says("ok"),
    )
    system.input.own_area = Rect(REGION.left + 40, REGION.top + 40, 100, 100)
    system.input.own_focus = True
    await system.ask("go")
    assert "protected_window" in system.model.results[1][0].text
    assert "protected_window" in system.model.results[2][0].text
    assert system.input.events == []
    assert system.input.typed == ""


async def test_bad_actions_are_reported_to_the_model(start) -> None:
    system = await start(
        acts(do("early", Click(at=Point(x=1, y=1)))),
        LOOK,
        acts(do("outside", Move(to=Point(x=5_000, y=1)))),
        acts(InvalidAction("bad", "there is no tool named 'x'"), TakeScreenshot("rest")),
        says("ok"),
    )
    assert await system.ask("go") is TurnOutcome.COMPLETED
    early, _, outside, bad = system.model.results
    assert "screenshot first" in early[0].text
    assert "out_of_bounds" in outside[0].text
    assert [r.failed for r in bad] == [True, True]


async def test_zoom_returns_native_pixels_enlarged(start) -> None:
    system = await start(LOOK, acts(ZoomIn("z", Point(x=10, y=10), Point(x=110, y=60))), says("ok"))
    await system.ask("go")
    result = system.model.results[1][0]
    with Image.open(io.BytesIO(result.png)) as image:
        assert image.width > 1_000
        assert image.width / image.height == pytest.approx(2, abs=0.01)
        # No video compression in between: the colour is exact.
        assert image.getpixel((50, 50)) == system.screen.color


async def test_stop_cancels_the_turn_and_the_conversation_stays_valid(start) -> None:
    system = await start(
        LOOK, acts(do("a", Wait(duration_ms=60_000)), TakeScreenshot("b")), says("second answer")
    )
    system.client.request("go")
    while len(system.model.results) < 1 or system.model.script[0:1] == []:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)
    system.client.stop()
    assert await system.outcome() is TurnOutcome.CANCELLED
    assert [(r.call_id, r.failed) for r in system.model.results[1]] == [("a", True), ("b", True)]
    assert await system.ask("again") is TurnOutcome.COMPLETED
    assert system.view.texts[-1] == ("second answer", True)


async def test_new_request_during_a_turn_reaches_the_model_and_stales_old_commands(start) -> None:
    system = await start(
        LOOK,
        acts(do("a", HoldKey(chord="a", duration_ms=300)), do("b", PressKey(chord="b"))),
        says("ok"),
    )

    def change(event: tuple[object, ...]) -> None:
        if event == ("key", 0, True) and len(system.input.events) == 1:
            system.client.request("actually, do this")

    system.input.on_event = change
    assert await system.ask("first") is TurnOutcome.COMPLETED
    assert system.model.requests == ["first", "actually, do this"]
    assert "stale_context" in system.model.results[1][1].text


async def test_blocked_action_runs_only_after_approval(start) -> None:
    blocked = Verdict(False, "Send the mail", "Sending cannot be undone.")
    guardian = ScriptedGuardian([blocked, blocked])
    click = acts(do("a", Click(at=Point(x=5, y=5))))
    system = await start(LOOK, click, says("sent"), click, says("unused"), guardian=guardian)

    system.client.request("mail it")
    check = await asyncio.wait_for(system.view.approvals.get(), 5)
    assert system.input.events == []
    system.client.decide("someone else's check", True)
    await asyncio.sleep(0.1)
    assert system.input.events == []
    system.client.decide(check, True)
    assert await system.outcome() is TurnOutcome.COMPLETED
    assert len(system.input.events) == 2

    system.client.request("again")
    system.client.decide(await asyncio.wait_for(system.view.approvals.get(), 5), False)
    assert await system.outcome() is TurnOutcome.DECLINED
    assert len(system.input.events) == 2
    # An approval is worded by the guardian, which reads the screen; it must not outlast its task.
    assert guardian.questions[1].requests == ("mail it", "again")


async def test_reaching_the_approval_card_does_not_cancel_what_was_approved(start) -> None:
    """Clicking Allow is the person using the mouse; the approved command must still run, in the
    application that had the keyboard before."""
    guardian = ScriptedGuardian([Verdict(False, "Send the mail", "Sending cannot be undone.")])
    system = await start(LOOK, acts(do("a", Click(at=Point(x=5, y=5)))), says("sent"), guardian=guardian)

    system.client.request("mail it")
    check = await asyncio.wait_for(system.view.approvals.get(), 5)
    system.user_does(UserAction.POINTER_MOVE)
    system.user_does(UserAction.POINTER_BUTTON)
    system.user_does(UserAction.POINTER_RELEASE)
    system.client.decide(check, True)
    assert await system.outcome() is TurnOutcome.COMPLETED
    # The client keeps noting the application in front; the approval gives the keyboard back to it.
    assert system.input.focus.count("restore") == 1 and system.input.focus[0] == "remember"
    assert len(system.input.events) == 2


async def test_a_request_typed_in_the_window_gives_the_keyboard_back(start) -> None:
    system = await start(LOOK, says("done"))
    system.input.own_focus = True
    assert await system.ask("type here") is TurnOutcome.COMPLETED
    assert "restore" in system.input.focus


async def test_looking_and_pointing_need_no_safety_check(start) -> None:
    guardian = ScriptedGuardian([])
    system = await start(LOOK, acts(do("a", Move(to=Point(x=5, y=5)))), says("ok"), guardian=guardian)
    assert await system.ask("look") is TurnOutcome.COMPLETED


async def test_reconnect_resumes_the_turn(start) -> None:
    system = await start(
        LOOK, acts(do("a", HoldKey(chord="a", duration_ms=60_000))), LOOK, says("still here")
    )

    def drop(event: tuple[object, ...]) -> None:
        if event == ("key", 0, True):
            asyncio.get_running_loop().create_task(next(iter(system.service._sockets)).close())

    system.input.on_event = drop
    assert await system.ask("go") is TurnOutcome.COMPLETED
    assert "connection_lost" in system.model.results[1][0].text
    assert system.input.events[-1] == ("key", 0, False)
    assert system.model.results[2][0].png is not None
    assert ConnectionState.RECONNECTING in system.view.states
    assert system.view.texts[-1] == ("still here", True)


async def test_no_picture_leaves_the_client_outside_a_turn(start) -> None:
    system = await start(LOOK, says("ok"))
    await asyncio.sleep(0.3)
    assert system.client._video._sequence == 0
    await system.ask("go")
    await asyncio.sleep(0.1)
    sent = system.client._video._sequence
    await asyncio.sleep(0.3)
    assert system.client._video._sequence == sent


async def test_record_holds_the_story_without_pictures(start) -> None:
    system = await start(LOOK, acts(do("a", TypeText(), "typed words")), says("ok"))
    await system.ask("go")
    await asyncio.sleep(0.1)
    events = system.store.events(system.client._session_id)
    kinds = [e.kind for e in events]
    assert kinds[0] is EventKind.REQUEST
    assert kinds[-1] is EventKind.OUTCOME
    assert "typed words" in str(events)
    assert "PNG" not in str(events)


async def test_wrong_token_is_final(start) -> None:
    system = await start(token="wrong")
    await asyncio.sleep(0.3)
    assert system.view.states[-1] is ConnectionState.CLOSED
    assert "401" in system.view.failures[0]


async def test_browsers_and_garbage_are_refused(start) -> None:
    system = await start()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with aiohttp.ClientSession() as http:
        async with http.get(system.url, headers={**headers, "Origin": "http://evil.example"}) as response:
            assert response.status == 403
        async with http.ws_connect(system.url, headers=headers) as socket:
            await socket.send_str('{"type":"turn.cancel"}')
            answer = await socket.receive_json()
            assert (answer["code"], answer["fatal"]) == ("invalid_message", True)


async def test_a_click_without_a_position_is_marked_where_the_cursor_is(start) -> None:
    guardian = ScriptedGuardian([Verdict(True, "", "")])
    system = await start(LOOK, acts(do("a", Click())), says("ok"), guardian=guardian)
    system.input.position = (REGION.left + 300, REGION.top + 120)
    assert await system.ask("go") is TurnOutcome.COMPLETED
    with Image.open(io.BytesIO(guardian.questions[0].screenshot.png)) as image:
        assert image.getpixel((316, 120)) == (255, 0, 255)


async def test_each_change_is_judged_on_the_screen_right_before_it(start) -> None:
    """A click may open a dialog; what is typed and pressed next is judged with that dialog in view."""
    guardian = ScriptedGuardian([Verdict(True, "", "")] * 3)
    steps = acts(
        do("a", Click(at=Point(x=1, y=1))),
        do("b", TypeText(), "name"),
        do("c", PressKey(chord="Return")),
    )
    system = await start(LOOK, steps, says("ok"), guardian=guardian)

    def repaint(event: tuple[object, ...]) -> None:
        if event[0] == "up":
            system.screen.color = (10, 200, 90)

    system.input.on_event = repaint
    assert await system.ask("go") is TurnOutcome.COMPLETED
    click, typing, enter = guardian.questions
    assert [type(step.command) for step in click.steps] == [Click]
    assert [type(step.command) for step in typing.steps] == [TypeText]
    # Enter is judged knowing what it submits.
    assert [step.command for step in enter.steps] == [PressKey(chord="Return")]
    assert [step.text for step in enter.done] == ["", "name"]
    with Image.open(io.BytesIO(typing.screenshot.png)) as image:
        red, green, _ = image.getpixel((5, 5))
        assert red < 30 < 180 < green


async def test_stop_while_the_reply_is_being_recorded_still_answers_every_call(start, monkeypatch) -> None:
    """Without an answer for each call the model's history is broken and every later request fails."""
    system = await start(LOOK, acts(do("a", PressKey(chord="x"))), says("ok"))
    store_event = system.store.add_event
    held = asyncio.Event()

    async def slow(session_id: str, kind: EventKind, body: object) -> None:
        if kind is EventKind.REPLY and any(a.call_id == "a" for a in body.actions):  # type: ignore[attr-defined]
            held.set()
            await asyncio.sleep(30)
        await store_event(session_id, kind, body)

    monkeypatch.setattr(system.store, "add_event", slow)
    system.client.request("go")
    await asyncio.wait_for(held.wait(), 5)
    system.client.stop()
    assert await system.outcome() is TurnOutcome.CANCELLED
    assert [result.call_id for result in system.model.results[-1]] == ["a"]


async def test_without_a_guardian_a_reply_goes_out_as_one_batch(start, monkeypatch) -> None:
    system = await start(LOOK, acts(*(do(f"c{i}", Click(at=Point(x=i, y=i))) for i in range(4))), says("ok"))
    async with asyncio.timeout(5):
        while not system.service._entries:
            await asyncio.sleep(0.01)
    [entry] = system.service._entries.values()
    desktop = entry.session.desktop
    batches: list[int] = []
    run = desktop.run

    async def counted(steps: list[Step], seen: int, revision: int) -> object:
        batches.append(len(steps))
        return await run(steps, seen, revision)

    monkeypatch.setattr(desktop, "run", counted)
    system.model.trickle = False  # all four calls arrive together
    assert await system.ask("go") is TurnOutcome.COMPLETED
    assert batches == [4]


async def test_a_call_runs_while_the_model_is_still_writing_the_reply(start, monkeypatch) -> None:
    clicks = acts(do("a", Click(at=Point(x=10, y=10))), do("b", Click(at=Point(x=20, y=20))))
    system = await start(LOOK, clicks, says("ok"))
    writing = asyncio.Event()
    system.model.held_after_first_call = writing

    def pressed_at() -> list[object]:
        return [event[3] for event in system.input.events if event[0] == "down"]

    system.client.request("go")
    async with asyncio.timeout(5):
        while not pressed_at():
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)
    assert len(pressed_at()) == 1  # the first click ran; the second is still being written
    writing.set()
    assert await system.outcome() is TurnOutcome.COMPLETED
    assert [result.call_id for result in system.model.results[-1]] == ["a", "b"]


async def test_an_approval_ends_with_a_new_request() -> None:
    agent = Agent(ScriptedModel(), None, None, None, step_limit=1, platform=Platform.WINDOWS)  # type: ignore[arg-type]
    agent.add_request(Request(1, "delete the file"))
    await agent._take_requests()
    agent._trust("(approved when asked, for this task only) Delete the file", approval=True)
    agent.add_request(Request(2, "now something else"))
    await agent._take_requests()
    assert agent._trusted_now() == ("delete the file", "now something else")


async def test_zooming_into_much_of_a_large_display_works(start) -> None:
    """The crop comes at the display's own resolution, larger than any frame."""
    zoom = ZoomIn("z", Point(x=0, y=0), Point(x=2000, y=1400))
    system = await start(LOOK, acts(zoom), says("ok"))
    system.screen.region = Rect(0, 0, 3840, 2160)
    await asyncio.sleep(0.5)
    assert await system.ask("go") is TurnOutcome.COMPLETED
    [result] = system.model.results[-1]
    assert not result.failed
    with Image.open(io.BytesIO(result.png)) as image:
        assert max(image.size) <= 2576


async def test_a_lost_desktop_is_not_reported_to_the_model_as_a_stop(start, monkeypatch) -> None:
    system = await start(LOOK, acts(do("a", PressKey(chord="x"))), says("ok"))
    async with asyncio.timeout(5):
        while not system.service._entries:
            await asyncio.sleep(0.01)
    [entry] = system.service._entries.values()

    async def unreachable(*_: object) -> None:
        raise DesktopError(ErrorCode.NO_SCREEN, "the client did not reconnect")

    monkeypatch.setattr(entry.session.desktop, "run", unreachable)
    assert await system.ask("go") is TurnOutcome.FAILED
    [result] = system.model.results[-1]
    assert "stopped" not in result.text
    assert "DesktopError" in result.text


async def test_scrolling_with_a_modifier_is_checked(start) -> None:
    guardian = ScriptedGuardian([Verdict(True, "", "")])
    zoom = Scroll(down=3, modifiers=(Modifier.CTRL,))
    system = await start(LOOK, acts(do("a", Scroll(down=3)), do("b", zoom)), says("ok"), guardian=guardian)
    assert await system.ask("go") is TurnOutcome.COMPLETED
    [question] = guardian.questions
    assert [step.command for step in question.steps] == [Scroll(down=3), zoom]


async def test_pictures_beyond_the_limits_are_refused(start) -> None:
    system = await start(LOOK, says("ok"))
    headers = {"Authorization": f"Bearer {TOKEN}"}
    huge = FrameMessage(BinaryKind.KEYFRAME, 1, 0, 60_000, 60_000, b"x").pack()
    async with aiohttp.ClientSession() as http, http.ws_connect(system.url, headers=headers) as socket:
        await socket.send_json({"type": "session.start", "platform": "other"})
        assert (await socket.receive_json())["type"] == "session.created"
        await socket.send_bytes(huge)
        error = await socket.receive_json()
    assert (error["code"], error["fatal"]) == ("invalid_message", True)


async def test_health_says_nothing_about_sessions(start) -> None:
    system = await start(LOOK, says("ok"))
    async with (
        aiohttp.ClientSession() as http,
        http.get(system.url.replace("/v1/session", "/healthz")) as response,
    ):
        assert await response.json() == {"status": "ok"}


async def test_a_window_that_would_drop_input_is_reported_not_clicked(start) -> None:
    """Windows drops input to an administrator's window without an error; success would be a lie."""
    system = await start(LOOK, acts(do("a", Click(at=Point(x=10, y=10)))), says("ok"))
    system.input.elevated_area = REGION
    assert await system.ask("go") is TurnOutcome.COMPLETED
    [result] = system.model.results[-1]
    assert result.failed and "administrator" in result.text
    assert system.input.events == []


async def test_a_model_that_wants_the_screen_gets_it_with_the_request_and_can_act_on_it(start) -> None:
    system = await start(acts(do("a", Click(at=Point(x=10, y=20)))), says("done"))
    system.model.wants_screen = True
    assert await system.ask("click it") is TurnOutcome.COMPLETED
    assert system.model.screens == 1
    # No screenshot was asked for, yet the click ran: it refers to the screen sent with the request.
    (acted,) = system.model.results
    assert not acted[0].failed
