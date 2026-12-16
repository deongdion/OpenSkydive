"""What the model draws over the screen for the person: boxes, arrows and labels."""

from __future__ import annotations

import gc
import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from openskydive.protocol.commands import Shape

if TYPE_CHECKING:
    import tkinter as tk

DesktopPoint = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Drawing:
    shape: Shape
    start: DesktopPoint | None
    end: DesktopPoint | None
    text: str


class Overlay(Protocol):
    """May be called from any thread."""

    def draw(self, drawing: Drawing) -> None: ...

    def clear(self) -> None: ...


_KEY = "#010203"
"""A color nothing is drawn in; Windows shows it as see-through."""
_INK = "#ff2d55"
_WIDTH = 4
_FONT = ("Segoe UI", 14, "bold")


class ScreenOverlay:
    """A window over every display that input passes through and screen capture leaves out (Windows)."""

    def __init__(
        self,
        root: tk.Tk,
        schedule: Callable[[Callable[[], None]], None],
        bounds: tuple[int, int, int, int],
        make_overlay: Callable[[int], None],
    ) -> None:
        import tkinter as tk

        self._schedule = schedule
        self._left, self._top, width, height = bounds
        self._window = window = tk.Toplevel(root)
        window.withdraw()
        window.overrideredirect(True)
        window.geometry(f"{width}x{height}+{self._left}+{self._top}")
        window.configure(background=_KEY)
        window.attributes("-transparentcolor", _KEY)
        window.attributes("-topmost", True)
        self._canvas = tk.Canvas(window, background=_KEY, highlightthickness=0, width=width, height=height)
        self._canvas.pack(fill="both", expand=True)
        window.update_idletasks()
        make_overlay(int(window.wm_frame(), 16))
        self._shown = False

    def draw(self, drawing: Drawing) -> None:
        self._schedule(lambda: self._draw(drawing))

    def clear(self) -> None:
        self._schedule(self._clear)

    def _local(self, point: DesktopPoint | None) -> tuple[int, int]:
        assert point is not None
        return point[0] - self._left, point[1] - self._top

    def _draw(self, drawing: Drawing) -> None:
        canvas = self._canvas
        match drawing.shape:
            case Shape.BOX:
                canvas.create_rectangle(
                    *self._local(drawing.start), *self._local(drawing.end), outline=_INK, width=_WIDTH
                )
            case Shape.ARROW:
                canvas.create_line(
                    *self._local(drawing.start),
                    *self._local(drawing.end),
                    fill=_INK,
                    width=_WIDTH,
                    arrow="last",
                    arrowshape=(18, 22, 8),
                )
            case Shape.LABEL:
                x, y = self._local(drawing.start)
                text = canvas.create_text(x, y, text=drawing.text, fill="white", font=_FONT, anchor="nw")
                left, top, right, bottom = canvas.bbox(text)
                back = canvas.create_rectangle(
                    left - 6, top - 3, right + 6, bottom + 3, fill=_INK, outline=""
                )
                canvas.tag_lower(back, text)
            case Shape.CLEAR:
                self._clear()
                return
        if not self._shown:
            self._window.deiconify()
            self._shown = True

    def _clear(self) -> None:
        self._canvas.delete("all")
        if self._shown:
            # Hidden while empty, so no window lingers over the screen.
            self._window.withdraw()
            self._shown = False


def screen_overlay(root: tk.Tk, schedule: Callable[[Callable[[], None]], None]) -> Overlay | None:
    """None where drawing over the screen is not supported yet."""
    if sys.platform == "win32":
        from .desktop.windows import make_overlay, virtual_screen

        return ScreenOverlay(root, schedule, virtual_screen(), make_overlay)
    return None


class BackgroundOverlay:
    """For a client without a window: a hidden Tk root on a thread of its own runs the overlay."""

    _POLL_MS = 30

    def __init__(self) -> None:
        self._calls: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._overlay: Overlay | None = None
        self.showing = False
        """Something drawn is on the screen."""
        self._failure: BaseException | None = None
        self._started = threading.Event()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="overlay", daemon=True)
        self._thread.start()
        self._started.wait()
        if self._failure is not None:
            raise self._failure

    @property
    def supported(self) -> bool:
        return self._overlay is not None

    def draw(self, drawing: Drawing) -> None:
        if self._overlay is not None:
            self._overlay.draw(drawing)
            self.showing = drawing.shape is not Shape.CLEAR

    def clear(self) -> None:
        if self._overlay is not None:
            self._overlay.clear()
            self.showing = False

    def close(self) -> None:
        self._closing.set()
        self._thread.join()

    def _run(self) -> None:
        self._serve()
        # Tk objects must be freed on the thread that made them, or Tcl aborts the process at exit.
        gc.collect()

    def _serve(self) -> None:
        from .window import new_root

        try:
            root = new_root()
            root.withdraw()
            self._overlay = screen_overlay(root, self._calls.put)
        except Exception as error:
            self._failure = error
            self._started.set()
            return
        self._started.set()

        def drain() -> None:
            while True:
                try:
                    call = self._calls.get_nowait()
                except queue.Empty:
                    break
                call()
            if self._closing.is_set():
                root.destroy()
            else:
                root.after(self._POLL_MS, drain)

        root.after(self._POLL_MS, drain)
        root.mainloop()
        self._overlay = None
        self.showing = False
