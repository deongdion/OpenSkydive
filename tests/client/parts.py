from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from openskydive.client.activity import UserAction, UserActivity
from openskydive.client.capture import CaptureError, open_screen
from openskydive.client.config import parse_settings
from openskydive.client.microphone import MicrophoneError, RecordedSpeech
from openskydive.protocol.commands import Click, Inspect, Move, Point, PressKey, Wait

AT = Point(x=1, y=1)


def test_what_counts_as_a_conflict() -> None:
    activity = UserActivity()
    activity.record(UserAction.POINTER_MOVE)
    assert activity.conflicts(Click(at=AT), holding=False, since_us=0)
    assert not activity.conflicts(Move(to=AT), holding=False, since_us=0)
    assert activity.conflicts(Move(to=AT), holding=True, since_us=0)
    assert not activity.conflicts(PressKey(chord="a"), holding=False, since_us=0)
    activity.record(UserAction.KEY)
    assert activity.conflicts(PressKey(chord="a"), holding=False, since_us=0)
    assert not activity.conflicts(Wait(duration_ms=1), holding=False, since_us=0)
    assert not activity.conflicts(Inspect(top_left=AT, bottom_right=AT), holding=False, since_us=0)


def test_a_held_button_blocks_and_one_release_is_enough() -> None:
    activity = UserActivity()
    far_future = 2**62
    activity.record(UserAction.POINTER_BUTTON)
    activity.record(UserAction.POINTER_BUTTON)
    assert activity.conflicts(PressKey(chord="a"), holding=False, since_us=far_future)
    activity.record(UserAction.POINTER_RELEASE)
    assert not activity.conflicts(PressKey(chord="a"), holding=False, since_us=far_future)


def test_settings_refuse_to_expose_the_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENSKYDIVE_TOKEN", "secret")
    assert parse_settings([]).connection.url == "http://127.0.0.1:8765/v1/session"
    assert parse_settings(["--server", "https://example.com/"]).connection.url.startswith("https://")
    for arguments in (["--server", "http://example.com"], ["--server", "ftp://x"], ["--fps", "0"]):
        with pytest.raises(SystemExit):
            parse_settings(arguments)
    assert parse_settings(["--server", "http://10.0.0.2:8765", "--allow-insecure"])
    monkeypatch.delenv("OPENSKYDIVE_TOKEN")
    with pytest.raises(SystemExit):
        parse_settings([])


def test_real_screen_is_captured_at_full_size() -> None:
    try:
        source = open_screen(fps=15, display=0)
    except CaptureError as error:
        pytest.skip(str(error))
    try:
        first, second = source.grab(), source.grab()
        assert (first.image.width, first.image.height) == (source.region.width, source.region.height)
        assert second.captured_at_us > first.captured_at_us
    finally:
        source.close()


@pytest.mark.parametrize(
    ("part", "usage"), [("client", "openskydive client"), ("server", "openskydive server")]
)
def test_each_part_has_its_command(part: str, usage: str, capsys: pytest.CaptureFixture[str]) -> None:
    from openskydive.__main__ import main

    with pytest.raises(SystemExit):
        main([part, "--help"])
    assert f"usage: {usage}" in capsys.readouterr().out


def test_protocol_command_prints_the_schemas(capsys: pytest.CaptureFixture[str]) -> None:
    from openskydive.__main__ import main

    main(["protocol"])
    printed = json.loads(capsys.readouterr().out)
    assert set(printed) == {"client", "server"}
    assert "oneOf" in json.dumps(printed["client"]) or "anyOf" in json.dumps(printed["client"])


async def test_a_monitor_that_cannot_start_leaves_nothing_running(monkeypatch: pytest.MonkeyPatch) -> None:
    from openskydive.client import __main__ as entry
    from openskydive.client.config import parse_settings
    from openskydive.client.desktop import InputError

    class Refusing:
        def start(self, on_action: object, on_stop: object) -> None:
            raise InputError("the stop shortcut is taken by another program")

    def no_session(**_: object) -> None:
        raise AssertionError("a session was started before the monitor")

    monkeypatch.setenv("OPENSKYDIVE_TOKEN", "t")
    monkeypatch.setattr(entry, "ClientSession", no_session)
    with pytest.raises(InputError):
        entry.build_session(parse_settings([]), None, None, Refusing())  # type: ignore[arg-type]


def test_the_portable_capture_notices_a_new_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    import mss

    from openskydive.client.capture import CaptureError, portable

    layout = {"width": 1920}

    class FakeMss:
        @property
        def monitors(self) -> list[dict[str, int]]:
            monitor = {"left": 0, "top": 0, "width": layout["width"], "height": 1080}
            return [monitor, monitor]

        def grab(self, area: dict[str, int]) -> object:
            raise AssertionError("not reached")

        def close(self) -> None:
            pass

        def __enter__(self) -> FakeMss:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    monkeypatch.setattr(mss, "MSS", FakeMss)
    monkeypatch.setattr(portable, "_LAYOUT_CHECK_SECONDS", 0.0)
    source = portable.PortableScreenSource(fps=1000, display=0)
    layout["width"] = 2560
    with pytest.raises(CaptureError, match="display changed"):
        source.grab()


def test_window_root_is_retried_when_tcl_cannot_read_its_files(monkeypatch: pytest.MonkeyPatch) -> None:
    import tkinter as tk

    from openskydive.client import window

    made: list[int] = []

    def flaky() -> object:
        made.append(1)
        if len(made) < 3:
            raise tk.TclError("Can't find a usable init.tcl in the following directories")
        return "root"

    monkeypatch.setattr(window.tk, "Tk", flaky)
    monkeypatch.setattr(window, "_ROOT_RETRY_SECONDS", 0)
    assert window.new_root() == "root"
    assert len(made) == 3


def test_window_root_other_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    import tkinter as tk

    from openskydive.client import window

    def broken() -> object:
        raise tk.TclError("no display name")

    monkeypatch.setattr(window.tk, "Tk", broken)
    with pytest.raises(tk.TclError, match="no display"):
        window.new_root()


def test_recorded_speech_plays_in_real_time_then_ends(tmp_path: Path) -> None:
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16_000)
        file.writeframes(b"\x01\x00" * 4_000)  # 0.25 s
    pieces: list[bytes] = []
    ended = threading.Event()
    speech = RecordedSpeech(path, ended.set)
    started = time.monotonic()
    speech.start(pieces.append)
    assert ended.wait(3)
    assert time.monotonic() - started >= 0.25
    speech.stop()
    assert b"".join(pieces) == b"\x01\x00" * 4_000
    assert [len(piece) for piece in pieces] == [3_200, 3_200, 1_600]


def test_recorded_speech_must_be_what_the_server_expects(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(44_100)
        file.writeframes(b"\x00" * 400)
    with pytest.raises(MicrophoneError, match="16000 Hz"):
        RecordedSpeech(path, lambda: None)


@pytest.mark.skipif(sys.platform != "win32", reason="drawing over the screen is Windows only")
def test_a_client_without_a_window_draws_and_exits_cleanly() -> None:
    """Tk objects freed on the wrong thread make Tcl abort the process at exit."""
    script = (
        "from openskydive.client.overlay import BackgroundOverlay, Drawing\n"
        "from openskydive.protocol.commands import Shape\n"
        "overlay = BackgroundOverlay()\n"
        "assert overlay.supported\n"
        "overlay.draw(Drawing(Shape.LABEL, (10, 10), None, 'x'))\n"
        "assert overlay.showing\n"
        "overlay.close()\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
