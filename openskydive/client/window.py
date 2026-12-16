"""The small window where the person asks, watches, approves and stops."""

from __future__ import annotations

import queue
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from tkinter import ttk

from openskydive.protocol.messages import MAX_REQUEST_CHARS, TurnOutcome

from .connection import ClientSession, ConnectionState
from .overlay import screen_overlay

_POLL_MS = 50
_STATE_TEXT = {
    ConnectionState.CONNECTING: "Connecting…",
    ConnectionState.READY: "Ready. Your screen is not being sent.",
    ConnectionState.WORKING: "Working. Your screen is being sent. Use the mouse or keyboard to take over.",
    ConnectionState.LISTENING: "Listening. Release the button when you are done.",
    ConnectionState.RECONNECTING: "Connection lost. Reconnecting…",
    ConnectionState.CLOSED: "Not connected.",
}
_OUTCOME_TEXT = {
    TurnOutcome.COMPLETED: "Done.",
    TurnOutcome.CANCELLED: "Stopped.",
    TurnOutcome.DECLINED: "Stopped: you did not approve the action.",
    TurnOutcome.REFUSED: "The model declined this request.",
    TurnOutcome.STEP_LIMIT: "Stopped: the step limit was reached.",
    TurnOutcome.FAILED: "The task failed.",
}


class Speaker(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    PROGRESS = "progress"
    NOTICE = "notice"


@dataclass(frozen=True, slots=True)
class _Approval:
    check_id: str
    action: str
    explanation: str


PostToSession = Callable[[Callable[[ClientSession], None]], None]


_ROOT_ATTEMPTS = 5
_ROOT_RETRY_SECONDS = 0.2


def new_root() -> tk.Tk:
    # Tcl reads its init.tcl at start. On Windows that read has failed with "couldn't read file ...:
    # No error" (seen twice on CI runners), which fits a file briefly held by another process such
    # as a virus scanner or a second Tcl starting at the same time. It has not been reproduced here.
    for attempt in range(_ROOT_ATTEMPTS):
        try:
            return tk.Tk()
        except tk.TclError as error:
            if "init.tcl" not in str(error) or attempt == _ROOT_ATTEMPTS - 1:
                raise
            time.sleep(_ROOT_RETRY_SECONDS)
    raise AssertionError("unreachable")


class MainWindow:
    """Implements `SessionView`. Session callbacks arrive on another thread and are queued for Tk."""

    def __init__(self, post: PostToSession, stop_hint: str) -> None:
        self._post = post
        self._updates: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._approval: _Approval | None = None
        self._root = root = new_root()
        root.title("OpenSkydive")
        root.minsize(380, 320)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self._state = tk.StringVar(value=_STATE_TEXT[ConnectionState.CONNECTING])
        status = ttk.Label(root, textvariable=self._state, wraplength=360, padding=8)
        status.grid(row=0, column=0, sticky="ew")

        self._log = tk.Text(root, wrap="word", state="disabled", height=12, padx=8, pady=8)
        self._log.tag_configure(Speaker.USER, font=("TkDefaultFont", 10, "bold"))
        self._log.tag_configure(Speaker.PROGRESS, foreground="#666666")
        self._log.tag_configure(Speaker.NOTICE, foreground="#a33a00")
        self._log.grid(row=1, column=0, sticky="nsew")

        self._card = ttk.Frame(root, padding=8)
        self._card_text = tk.StringVar()
        ttk.Label(self._card, textvariable=self._card_text, wraplength=360).pack(anchor="w")
        buttons = ttk.Frame(self._card)
        buttons.pack(anchor="e", pady=(8, 0))
        ttk.Button(buttons, text="Don't allow", command=lambda: self._decide(False)).pack(side="left")
        ttk.Button(buttons, text="Allow once", command=lambda: self._decide(True)).pack(side="left")

        composer = ttk.Frame(root, padding=8)
        composer.grid(row=3, column=0, sticky="ew")
        composer.columnconfigure(0, weight=1)
        self._entry = tk.Text(composer, height=3, wrap="word")
        self._entry.grid(row=0, column=0, sticky="ew")
        self._entry.bind("<Return>", self._submit_key)
        ttk.Button(composer, text="Send", command=self._submit).grid(row=0, column=1, sticky="ns")
        # Hold to speak, like a walkie-talkie: what is said while it is down becomes the request.
        self._speak = ttk.Button(composer, text="Hold to speak")
        self._speak.bind("<ButtonPress-1>", lambda _: self._post(lambda session: session.start_voice()))
        self._speak.bind("<ButtonRelease-1>", lambda _: self._end_voice())
        ttk.Button(composer, text=f"Stop ({stop_hint})", command=self._stop).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0)
        )
        root.after(_POLL_MS, self._drain)
        self.overlay = screen_overlay(root, self._updates.put)

    def run(self) -> None:
        self._entry.focus_set()
        self._root.mainloop()

    # Person

    def _submit_key(self, event: tk.Event[tk.Text]) -> str | None:
        shift = 0x0001
        if isinstance(event.state, int) and event.state & shift:
            return None
        self._submit()
        return "break"

    def _submit(self) -> None:
        text = self._entry.get("1.0", "end").strip()
        if not text:
            return
        if len(text) > MAX_REQUEST_CHARS:
            self._write(Speaker.NOTICE, f"A request can have at most {MAX_REQUEST_CHARS} characters.")
            return
        self._entry.delete("1.0", "end")
        self._write(Speaker.USER, text)
        self._hide_approval()
        self._post(lambda session: session.request(text))
        self._step_aside()

    def _end_voice(self) -> None:
        self._post(lambda session: session.end_voice())
        self._step_aside()

    def _step_aside(self) -> None:
        """Get out of the way while the model works: this window would cover what it needs, and models
        trained without it (EvoCUA, UI-TARS) took it for part of the task and tried to close it. The stop
        shortcut still works; the window comes back for an approval and when the turn ends."""
        if self._root.state() == "normal":
            self._root.iconify()

    def _come_back(self) -> None:
        if self._root.state() == "iconic":
            self._root.deiconify()

    def _stop(self) -> None:
        self._hide_approval()
        self._post(lambda session: session.stop())

    def _decide(self, approved: bool) -> None:
        approval = self._approval
        self._hide_approval()
        if approval is not None:
            self._post(lambda session: session.decide(approval.check_id, approved))
            if approved:
                self._step_aside()

    # SessionView

    def state_changed(self, state: ConnectionState) -> None:
        self._updates.put(lambda: self._state.set(_STATE_TEXT[state]))

    def assistant_said(self, text: str, final: bool) -> None:
        self._updates.put(lambda: self._write(Speaker.ASSISTANT if final else Speaker.PROGRESS, text))

    def approval_needed(self, check_id: str, action: str, explanation: str) -> None:
        self._updates.put(lambda: self._show_approval(_Approval(check_id, action, explanation)))

    def turn_finished(self, outcome: TurnOutcome) -> None:
        self._updates.put(self._hide_approval)
        self._updates.put(lambda: self._write(Speaker.NOTICE, _OUTCOME_TEXT[outcome]))
        self._updates.put(self._come_back)

    def failed(self, message: str) -> None:
        self._updates.put(lambda: self._write(Speaker.NOTICE, message))
        self._updates.put(self._come_back)

    def speech_available(self, available: bool) -> None:
        self._updates.put(lambda: self._show_speak(available))

    def voice_heard(self, text: str) -> None:
        self._updates.put(lambda: self._write(Speaker.USER, text))

    def _show_speak(self, available: bool) -> None:
        if available:
            self._speak.grid(row=0, column=2, sticky="ns", padx=(4, 0))
        else:
            self._speak.grid_remove()

    # Tk thread

    def _drain(self) -> None:
        while True:
            try:
                update = self._updates.get_nowait()
            except queue.Empty:
                break
            update()
        self._root.after(_POLL_MS, self._drain)

    def _write(self, speaker: Speaker, text: str) -> None:
        self._log.configure(state="normal")
        self._log.insert("end", text + "\n\n", speaker)
        self._log.configure(state="disabled")
        self._log.see("end")

    def _show_approval(self, approval: _Approval) -> None:
        self._approval = approval
        self._card_text.set(f"Allow this?\n{approval.action}\n\n{approval.explanation}")
        self._card.grid(row=2, column=0, sticky="ew")
        # Come into view without taking the keyboard focus away.
        if self._root.state() == "iconic":
            self._root.deiconify()
        self._root.attributes("-topmost", True)

    def _hide_approval(self) -> None:
        self._approval = None
        self._card.grid_remove()
        self._root.attributes("-topmost", False)
