"""The Windows pieces that can be checked without injecting input or showing a window."""

from __future__ import annotations

import ctypes
import sys
import time
from typing import Any

import pytest

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)

from openskydive.client.capture import open_screen
from openskydive.client.connection import ConnectionState
from openskydive.client.desktop import UnmappedKeyError
from openskydive.client.desktop import windows as win
from openskydive.client.window import MainWindow
from openskydive.protocol.keys import KeyChord
from openskydive.protocol.messages import TextKind, TurnOutcome


def test_structures_have_the_sizes_windows_expects() -> None:
    # 64-bit sizes from the Windows SDK headers. SendInput and Raw Input reject anything else.
    assert ctypes.sizeof(win._INPUT) == 40
    assert ctypes.sizeof(win._RAWINPUTHEADER) == 24
    assert ctypes.sizeof(win._RAWMOUSE) == 24
    assert ctypes.sizeof(win._RAWKEYBOARD) == 16
    assert ctypes.sizeof(win._RAWINPUT) == 48
    assert ctypes.sizeof(win._RAWINPUTDEVICE) == 16


def test_chords_resolve_to_keys() -> None:
    backend = win.WindowsInput()
    assert backend.resolve(KeyChord.parse("ctrl+shift+S")) == (win.Vk.CONTROL, win.Vk.SHIFT, ord("S"))
    assert backend.resolve(KeyChord.parse("Return")) == (win.Vk.RETURN,)
    assert backend.resolve(KeyChord.parse("A")) == (win.Vk.SHIFT, ord("A"))


def test_monitor_starts_and_stops() -> None:
    monitor = win.WindowsActivityMonitor()
    monitor.start(lambda action: None, lambda: None)
    assert monitor._window
    monitor.close()
    assert monitor._thread is not None
    assert not monitor._thread.is_alive()


def test_window_shows_and_answers_an_approval() -> None:
    calls: list[tuple[Any, ...]] = []

    class Session:
        def decide(self, *values: Any) -> None:
            calls.append(("decide", *values))

        def request(self, *values: Any) -> None:
            calls.append(("request", *values))

    window = MainWindow(lambda action: action(Session()), "keys")  # type: ignore[arg-type]
    root = window._root
    # Never shown: withdrawn before Tk maps it.
    root.withdraw()

    def settle() -> None:
        end = time.monotonic() + 0.2
        while time.monotonic() < end:
            root.update()

    try:
        window.state_changed(ConnectionState.WORKING)
        window.assistant_said("Looking", TextKind.THINKING)
        window.approval_needed("check", "Send the mail", "It cannot be undone.")
        settle()
        assert "being sent" in window._state.get()
        assert "Send the mail" in window._card_text.get()
        assert window._card.winfo_manager() == "grid"
        window._decide(True)
        window._decide(True)
        assert calls == [("decide", "check", True)]
        assert window._card.winfo_manager() == ""
        window._entry.insert("1.0", "  do it  ")
        window._submit()
        assert calls[-1] == ("request", "do it")
        window.turn_finished(TurnOutcome.COMPLETED)
        settle()
        assert "Done." in window._log.get("1.0", "end")
    finally:
        root.destroy()


def test_fast_capture_can_be_reopened() -> None:
    """The client opens the screen again for every request."""
    kinds = []
    for _ in range(6):
        source = open_screen(fps=30, display=0)
        source.grab()
        kinds.append(type(source))
        source.close()
    assert len(set(kinds)) == 1


def test_a_character_outside_the_basic_plane_is_not_a_key() -> None:
    with pytest.raises(UnmappedKeyError):
        win.WindowsInput().resolve(KeyChord(key="\U0001f600"))


def test_the_privilege_of_a_process_can_be_read() -> None:
    import os

    level = win.integrity_level(os.getpid())
    assert level is not None and 0x2000 <= level <= 0x4000
    assert win.integrity_level(0) is None


def test_a_key_release_is_not_the_person_acting() -> None:
    from openskydive.client.activity import UserAction

    assert win.key_actions(0, 0) == [UserAction.KEY]
    assert win.key_actions(1, 0) == []  # RI_KEY_BREAK: released.
    assert win.key_actions(0, win.EVENT_TAG) == []  # Sent by OpenSkydive itself.


def test_the_window_below_is_one_the_person_could_use() -> None:
    from openskydive.client.window import new_root

    root = new_root()
    try:
        root.update()
        own = int(root.wm_frame(), 16)
        below = win._window_below(own)
        # Not re-checked for visibility: other windows may change between the two calls.
        assert below is None or not win._is_own_window(below)
    finally:
        root.destroy()
