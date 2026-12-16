"""Rules for sharing one mouse and keyboard with the person at the computer. The person always wins."""

from __future__ import annotations

import threading
from enum import StrEnum

from openskydive.protocol.commands import Command, InputDevice, Move

from .clock import now_us


class UserAction(StrEnum):
    POINTER_MOVE = "pointer_move"
    POINTER_BUTTON = "pointer_button"
    POINTER_RELEASE = "pointer_release"
    WHEEL = "wheel"
    KEY = "key"


_ALL = frozenset(UserAction)
_WITHOUT_POINTER_MOVE = _ALL - {UserAction.POINTER_MOVE}


def conflicting_actions(command: Command, holding: bool) -> frozenset[UserAction]:
    """User actions that interrupt `command`. `holding`: the model keeps a mouse button pressed."""
    if command.device is InputDevice.NONE:
        return frozenset()
    if holding:
        return _ALL
    if command.device is InputDevice.KEYBOARD or isinstance(command, Move):
        return _WITHOUT_POINTER_MOVE
    return _ALL


class UserActivity:
    """Remembers when the person last did each kind of thing. Written by the monitor thread."""

    def __init__(self) -> None:
        self._last: dict[UserAction, int] = {}
        self._pressed = False
        self._excused_us = -1
        self._lock = threading.Lock()

    def excuse(self) -> None:
        """Input so far no longer interrupts commands: the person approved what comes next, and reaching
        the approval card took the mouse or keyboard."""
        with self._lock:
            self._excused_us = now_us()

    def record(self, action: UserAction) -> None:
        with self._lock:
            self._last[action] = now_us()
            if action is UserAction.POINTER_BUTTON:
                self._pressed = True
            elif action is UserAction.POINTER_RELEASE:
                # Not a count: one release that never arrives (secure desktop) would block the model forever.
                self._pressed = False

    def last_us(self) -> int:
        """When the person last did anything; -1 if never."""
        with self._lock:
            return max(self._last.values(), default=-1)

    def conflicts(self, command: Command, holding: bool, since_us: int) -> bool:
        actions = conflicting_actions(command, holding)
        with self._lock:
            if actions and self._pressed:
                return True
            since_us = max(since_us, self._excused_us + 1)
            return any(self._last.get(action, -1) >= since_us for action in actions)
