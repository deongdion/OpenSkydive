from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from openskydive.protocol.commands import MouseButton
from openskydive.protocol.keys import KeyChord

from ..activity import UserAction

KeyCode = int


class InputError(RuntimeError):
    """The operating system refused the input."""


class UnmappedKeyError(InputError):
    """The keyboard layout has no key for a character."""


class InputBackend(Protocol):
    """Synthetic input. Coordinates are desktop coordinates, as in `ScreenSource.region`."""

    def cursor(self) -> tuple[int, int]: ...

    def move(self, x: int, y: int, held: MouseButton | None) -> None: ...

    def button(self, button: MouseButton, down: bool, click_count: int) -> None: ...

    def scroll(self, down: int, right: int) -> None: ...

    def resolve(self, chord: KeyChord) -> tuple[KeyCode, ...]:
        """Keys to press, in order. Raises `UnmappedKeyError` if the layout lacks one."""
        ...

    def key(self, code: KeyCode, down: bool) -> None: ...

    def type_text(self, text: str) -> None:
        """Enter characters directly, independent of the keyboard layout."""
        ...

    def owns_point(self, x: int, y: int) -> bool:
        """Whether a window of this process is on top there. The model must not operate it."""
        ...

    def owns_focus(self) -> bool:
        """Whether key strokes would go to this process."""
        ...

    def remember_focus(self) -> None:
        """Note the application that has the keyboard, unless it is this one, for `restore_focus`."""
        ...

    def restore_focus(self) -> None:
        """Give the keyboard back to the remembered application, as clicking this window took it."""
        ...

    def refuses_point(self, x: int, y: int) -> bool:
        """Whether the window there would drop synthetic input without any error (Windows: it runs with
        higher privileges than this process)."""
        ...

    def refuses_focus(self) -> bool:
        """The same for the window that gets key strokes."""
        ...


OnUserAction = Callable[[UserAction], None]
OnStop = Callable[[], object]


class ActivityMonitor(Protocol):
    """Reports real input, ignoring what the backend of the same process injected."""

    def start(self, on_action: OnUserAction, on_stop: OnStop) -> None: ...

    def close(self) -> None: ...
