"""macOS input: Quartz events to act, a listen-only event tap to notice the person.

Needs the Accessibility, Input Monitoring and Screen Recording permissions.
"""

from __future__ import annotations

import os
import secrets
import threading
from typing import Any

import Quartz as Q
from AppKit import NSWorkspace

from openskydive.protocol.commands import MouseButton
from openskydive.protocol.keys import KeyChord, Modifier, NamedKey

from ..activity import UserAction
from .base import InputError, KeyCode, OnStop, OnUserAction, UnmappedKeyError

EVENT_TAG = secrets.randbelow(0x7FFF_FFFF) + 1

# Virtual key codes from Carbon's HIToolbox/Events.h. Characters follow the US layout.
_MODIFIERS = {Modifier.CTRL: 0x3B, Modifier.SHIFT: 0x38, Modifier.ALT: 0x3A, Modifier.META: 0x37}
_MODIFIER_FLAGS = {
    0x3B: Q.kCGEventFlagMaskControl,
    0x38: Q.kCGEventFlagMaskShift,
    0x3A: Q.kCGEventFlagMaskAlternate,
    0x37: Q.kCGEventFlagMaskCommand,
}
_NAMED = {
    NamedKey.ENTER: 0x24,
    NamedKey.TAB: 0x30,
    NamedKey.ESCAPE: 0x35,
    NamedKey.SPACE: 0x31,
    NamedKey.BACKSPACE: 0x33,
    NamedKey.DELETE: 0x75,
    NamedKey.INSERT: 0x72,
    NamedKey.UP: 0x7E,
    NamedKey.DOWN: 0x7D,
    NamedKey.LEFT: 0x7B,
    NamedKey.RIGHT: 0x7C,
    NamedKey.HOME: 0x73,
    NamedKey.END: 0x77,
    NamedKey.PAGE_UP: 0x74,
    NamedKey.PAGE_DOWN: 0x79,
    NamedKey.CAPS_LOCK: 0x39,
    NamedKey.F1: 0x7A,
    NamedKey.F2: 0x78,
    NamedKey.F3: 0x63,
    NamedKey.F4: 0x76,
    NamedKey.F5: 0x60,
    NamedKey.F6: 0x61,
    NamedKey.F7: 0x62,
    NamedKey.F8: 0x64,
    NamedKey.F9: 0x65,
    NamedKey.F10: 0x6D,
    NamedKey.F11: 0x67,
    NamedKey.F12: 0x6F,
}
_CHARACTERS = {
    **dict(zip("asdfhgzxcv", range(0x00, 0x0A), strict=True)),
    **dict(zip("bqweryt123465=97-80]ou[ip", range(0x0B, 0x24), strict=True)),
    **dict(zip("lj'k;\\,/nm.", range(0x25, 0x30), strict=True)),
    "`": 0x32,
    " ": 0x31,
}
_SHIFTED = dict(zip('!@#$%^&*()_+{}|:"<>?~', "1234567890-=[]\\;',./`", strict=True))

_BUTTONS = {
    MouseButton.LEFT: (Q.kCGMouseButtonLeft, Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp),
    MouseButton.RIGHT: (Q.kCGMouseButtonRight, Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp),
    MouseButton.MIDDLE: (Q.kCGMouseButtonCenter, Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp),
}
_DRAGS = {
    MouseButton.LEFT: Q.kCGEventLeftMouseDragged,
    MouseButton.RIGHT: Q.kCGEventRightMouseDragged,
    MouseButton.MIDDLE: Q.kCGEventOtherMouseDragged,
}
# CGEventKeyboardSetUnicodeString keeps at most 20 UTF-16 units per event.
_UNICODE_UNITS_PER_EVENT = 20

_STOP_KEY = _NAMED[NamedKey.BACKSPACE]
_STOP_FLAGS = Q.kCGEventFlagMaskControl | Q.kCGEventFlagMaskAlternate


def _topmost_owner(x: int, y: int) -> int | None:
    options = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
    for window in Q.CGWindowListCopyWindowInfo(options, Q.kCGNullWindowID) or []:
        bounds = window[Q.kCGWindowBounds]
        inside_x = bounds["X"] <= x < bounds["X"] + bounds["Width"]
        if inside_x and bounds["Y"] <= y < bounds["Y"] + bounds["Height"]:
            return int(window[Q.kCGWindowOwnerPID])
    return None


class MacInput:
    def __init__(self) -> None:
        if not Q.CGPreflightPostEventAccess():
            Q.CGRequestPostEventAccess()
            raise InputError("grant Accessibility access in System Settings, then start the client again")
        self._source = Q.CGEventSourceCreate(Q.kCGEventSourceStateHIDSystemState)
        self._flags = 0
        self._focus: Any = None

    def _post(self, event: Any) -> None:
        if event is None:
            raise InputError("macOS did not create the input event")
        Q.CGEventSetIntegerValueField(event, Q.kCGEventSourceUserData, EVENT_TAG)
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    def cursor(self) -> tuple[int, int]:
        location = Q.CGEventGetLocation(Q.CGEventCreate(None))
        return int(location.x), int(location.y)

    def move(self, x: int, y: int, held: MouseButton | None) -> None:
        kind = Q.kCGEventMouseMoved if held is None else _DRAGS[held]
        button = Q.kCGMouseButtonLeft if held is None else _BUTTONS[held][0]
        self._post(Q.CGEventCreateMouseEvent(self._source, kind, (x, y), button))

    def button(self, button: MouseButton, down: bool, click_count: int) -> None:
        number, pressed, released = _BUTTONS[button]
        kind = pressed if down else released
        event = Q.CGEventCreateMouseEvent(self._source, kind, self.cursor(), number)
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, click_count)
        Q.CGEventSetFlags(event, self._flags)
        self._post(event)

    def scroll(self, down: int, right: int) -> None:
        event = Q.CGEventCreateScrollWheelEvent(self._source, Q.kCGScrollEventUnitLine, 2, -down, -right)
        Q.CGEventSetFlags(event, self._flags)
        self._post(event)

    def resolve(self, chord: KeyChord) -> tuple[KeyCode, ...]:
        codes = [_MODIFIERS[m] for m in chord.modifiers]
        if chord.key is None:
            return tuple(codes)
        if isinstance(chord.key, NamedKey):
            if chord.key not in _NAMED:
                raise UnmappedKeyError(f"a Mac keyboard has no {chord.key} key")
            return (*codes, _NAMED[chord.key])
        character = chord.key.lower() if codes else chord.key
        shift = character in _SHIFTED or character.isupper()
        base = _SHIFTED.get(character, character.lower())
        if base not in _CHARACTERS:
            raise UnmappedKeyError(f"the keyboard layout has no key for {character!r}")
        if shift and _MODIFIERS[Modifier.SHIFT] not in codes:
            codes.append(_MODIFIERS[Modifier.SHIFT])
        return (*codes, _CHARACTERS[base])

    def key(self, code: KeyCode, down: bool) -> None:
        flag = _MODIFIER_FLAGS.get(code, 0)
        self._flags = self._flags | flag if down else self._flags & ~flag
        event = Q.CGEventCreateKeyboardEvent(self._source, code, down)
        Q.CGEventSetFlags(event, self._flags)
        self._post(event)

    def type_text(self, text: str) -> None:
        chunk: list[str] = []
        units = 0
        for character in text:
            width = len(character.encode("utf-16-le")) // 2
            if units + width > _UNICODE_UNITS_PER_EVENT:
                self._type_chunk("".join(chunk), units)
                chunk, units = [], 0
            chunk.append(character)
            units += width
        if chunk:
            self._type_chunk("".join(chunk), units)

    def _type_chunk(self, text: str, units: int) -> None:
        for down in (True, False):
            event = Q.CGEventCreateKeyboardEvent(self._source, 0, down)
            Q.CGEventSetFlags(event, 0)
            Q.CGEventKeyboardSetUnicodeString(event, units, text)
            self._post(event)

    def owns_point(self, x: int, y: int) -> bool:
        return _topmost_owner(x, y) == os.getpid()

    def remember_focus(self) -> None:
        application = NSWorkspace.sharedWorkspace().frontmostApplication()
        if application is not None and application.processIdentifier() != os.getpid():
            self._focus = application

    def restore_focus(self) -> None:
        if self._focus is not None and not self._focus.isTerminated():
            self._focus.activateWithOptions_(0)

    def refuses_point(self, x: int, y: int) -> bool:
        return False

    def refuses_focus(self) -> bool:
        return False

    def owns_focus(self) -> bool:
        application = NSWorkspace.sharedWorkspace().frontmostApplication()
        return application is not None and application.processIdentifier() == os.getpid()


_ACTIONS = {
    Q.kCGEventMouseMoved: UserAction.POINTER_MOVE,
    Q.kCGEventLeftMouseDragged: UserAction.POINTER_MOVE,
    Q.kCGEventRightMouseDragged: UserAction.POINTER_MOVE,
    Q.kCGEventOtherMouseDragged: UserAction.POINTER_MOVE,
    Q.kCGEventLeftMouseDown: UserAction.POINTER_BUTTON,
    Q.kCGEventRightMouseDown: UserAction.POINTER_BUTTON,
    Q.kCGEventOtherMouseDown: UserAction.POINTER_BUTTON,
    Q.kCGEventLeftMouseUp: UserAction.POINTER_RELEASE,
    Q.kCGEventRightMouseUp: UserAction.POINTER_RELEASE,
    Q.kCGEventOtherMouseUp: UserAction.POINTER_RELEASE,
    Q.kCGEventScrollWheel: UserAction.WHEEL,
    Q.kCGEventKeyDown: UserAction.KEY,
    Q.kCGEventFlagsChanged: UserAction.KEY,
}


class MacActivityMonitor:
    """Control+Option+Delete (backspace) stops the model from anywhere."""

    def __init__(self) -> None:
        self._loop: Any = None
        self._ready = threading.Event()
        self._failed = False
        self._thread: threading.Thread | None = None

    def start(self, on_action: OnUserAction, on_stop: OnStop) -> None:
        self._thread = threading.Thread(
            target=self._run, args=(on_action, on_stop), name="activity", daemon=True
        )
        self._thread.start()
        self._ready.wait()
        if self._failed:
            raise InputError("grant Input Monitoring access in System Settings, then start again")

    def close(self) -> None:
        if self._loop is not None:
            Q.CFRunLoopStop(self._loop)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self, on_action: OnUserAction, on_stop: OnStop) -> None:
        tap: Any = None

        def handle(_proxy: Any, kind: int, event: Any, _info: Any) -> Any:
            if kind in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
                Q.CGEventTapEnable(tap, True)
            elif Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData) != EVENT_TAG:
                code = Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode)
                held = Q.CGEventGetFlags(event) & _STOP_FLAGS
                if kind == Q.kCGEventKeyDown and code == _STOP_KEY and held == _STOP_FLAGS:
                    on_stop()
                on_action(_ACTIONS[kind])
            return event

        mask = 0
        for kind in _ACTIONS:
            mask |= Q.CGEventMaskBit(kind)
        tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap, Q.kCGHeadInsertEventTap, Q.kCGEventTapOptionListenOnly, mask, handle, None
        )
        if tap is None:
            self._failed = True
            self._ready.set()
            return
        self._loop = Q.CFRunLoopGetCurrent()
        source = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
        Q.CFRunLoopAddSource(self._loop, source, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(tap, True)
        self._ready.set()
        Q.CFRunLoopRun()
