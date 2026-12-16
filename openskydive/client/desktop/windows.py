"""Windows input: SendInput to act, Raw Input to notice the person without slowing their input down."""

from __future__ import annotations

import ctypes
import logging
import os
import secrets
import sys
import threading
from ctypes import wintypes
from enum import IntEnum, IntFlag
from typing import Any

from openskydive.protocol.commands import MouseButton
from openskydive.protocol.keys import KeyChord, Modifier, NamedKey

from ..activity import UserAction
from .base import InputError, KeyCode, OnStop, OnUserAction, UnmappedKeyError

# Windows only. This also tells type checkers on other systems to skip the rest.
assert sys.platform == "win32"

log = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# Marks our own events so the monitor can tell them from the person's. New for every process.
EVENT_TAG = secrets.randbelow(0x7FFF_FFFF) + 1

ULONG_PTR = ctypes.c_size_t
LRESULT = ctypes.c_ssize_t


class Vk(IntEnum):
    BACK = 0x08
    TAB = 0x09
    RETURN = 0x0D
    SHIFT = 0x10
    CONTROL = 0x11
    MENU = 0x12
    CAPITAL = 0x14
    ESCAPE = 0x1B
    SPACE = 0x20
    PRIOR = 0x21
    NEXT = 0x22
    END = 0x23
    HOME = 0x24
    LEFT = 0x25
    UP = 0x26
    RIGHT = 0x27
    DOWN = 0x28
    SNAPSHOT = 0x2C
    INSERT = 0x2D
    DELETE = 0x2E
    LWIN = 0x5B
    F1 = 0x70


_MODIFIERS = {
    Modifier.CTRL: Vk.CONTROL,
    Modifier.SHIFT: Vk.SHIFT,
    Modifier.ALT: Vk.MENU,
    Modifier.META: Vk.LWIN,
}
_NAMED: dict[NamedKey, int] = {
    NamedKey.ENTER: Vk.RETURN,
    NamedKey.TAB: Vk.TAB,
    NamedKey.ESCAPE: Vk.ESCAPE,
    NamedKey.SPACE: Vk.SPACE,
    NamedKey.BACKSPACE: Vk.BACK,
    NamedKey.DELETE: Vk.DELETE,
    NamedKey.INSERT: Vk.INSERT,
    NamedKey.UP: Vk.UP,
    NamedKey.DOWN: Vk.DOWN,
    NamedKey.LEFT: Vk.LEFT,
    NamedKey.RIGHT: Vk.RIGHT,
    NamedKey.HOME: Vk.HOME,
    NamedKey.END: Vk.END,
    NamedKey.PAGE_UP: Vk.PRIOR,
    NamedKey.PAGE_DOWN: Vk.NEXT,
    NamedKey.CAPS_LOCK: Vk.CAPITAL,
    NamedKey.PRINT_SCREEN: Vk.SNAPSHOT,
    **{NamedKey(f"f{n}"): Vk.F1 + n - 1 for n in range(1, 13)},
}
# Keys that share a scan code with the numeric pad and need the extended flag to be told apart.
_EXTENDED = {
    Vk.PRIOR, Vk.NEXT, Vk.END, Vk.HOME, Vk.LEFT, Vk.UP, Vk.RIGHT, Vk.DOWN,
    Vk.SNAPSHOT, Vk.INSERT, Vk.DELETE, Vk.LWIN,
}  # fmt: skip


class _InputType(IntEnum):
    MOUSE = 0
    KEYBOARD = 1


class _Mouse(IntFlag):
    MOVE = 0x0001
    LEFTDOWN = 0x0002
    LEFTUP = 0x0004
    RIGHTDOWN = 0x0008
    RIGHTUP = 0x0010
    MIDDLEDOWN = 0x0020
    MIDDLEUP = 0x0040
    WHEEL = 0x0800
    HWHEEL = 0x1000
    VIRTUALDESK = 0x4000
    ABSOLUTE = 0x8000


class _Key(IntFlag):
    EXTENDED = 0x0001
    UP = 0x0002
    UNICODE = 0x0004


_BUTTONS = {
    MouseButton.LEFT: (_Mouse.LEFTDOWN, _Mouse.LEFTUP),
    MouseButton.RIGHT: (_Mouse.RIGHTDOWN, _Mouse.RIGHTUP),
    MouseButton.MIDDLE: (_Mouse.MIDDLEDOWN, _Mouse.MIDDLEUP),
}
WHEEL_DELTA = 120


class _Metric(IntEnum):
    SWAP_BUTTON = 23
    DESKTOP_LEFT = 76
    DESKTOP_TOP = 77
    DESKTOP_WIDTH = 78
    DESKTOP_HEIGHT = 79


class _ShiftState(IntFlag):
    """High byte of VkKeyScanEx."""

    SHIFT = 1
    CONTROL = 2
    ALT = 4


_SHIFT_STATE_KEYS = {_ShiftState.SHIFT: Vk.SHIFT, _ShiftState.CONTROL: Vk.CONTROL, _ShiftState.ALT: Vk.MENU}


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _InputUnion)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.IsWindow.argtypes = [wintypes.HWND]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetKeyboardLayout.restype = wintypes.HKL
user32.VkKeyScanExW.argtypes = [wintypes.WCHAR, wintypes.HKL]
user32.VkKeyScanExW.restype = ctypes.c_short


def make_dpi_aware() -> None:
    """Use physical pixels everywhere. Must run before the process creates a window."""
    per_monitor_v2 = ctypes.c_void_p(-4)
    user32.SetProcessDpiAwarenessContext(per_monitor_v2)


def _mouse(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
    event = _MOUSEINPUT(dx, dy, data & 0xFFFF_FFFF, flags, 0, EVENT_TAG)
    return _INPUT(_InputType.MOUSE, _InputUnion(mi=event))


def _keyboard(vk: int, scan: int, flags: int) -> _INPUT:
    return _INPUT(_InputType.KEYBOARD, _InputUnion(ki=_KEYBDINPUT(vk, scan, flags, 0, EVENT_TAG)))


def _send(*events: _INPUT) -> None:
    array = (_INPUT * len(events))(*events)
    if user32.SendInput(len(events), array, ctypes.sizeof(_INPUT)) != len(events):
        raise InputError(f"Windows blocked the input (error {ctypes.get_last_error()})")


def _process_of(window: int | None) -> int | None:
    if not window:
        return None
    process = wintypes.DWORD()
    user32.GetWindowThreadProcessId(window, ctypes.byref(process))
    return process.value


# Drawing over the screen

_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_CWP_SKIPINVISIBLE = 0x0001
_CWP_SKIPTRANSPARENT = 0x0004

user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
user32.GetDesktopWindow.restype = wintypes.HWND
user32.ChildWindowFromPointEx.argtypes = [wintypes.HWND, wintypes.POINT, wintypes.UINT]
user32.ChildWindowFromPointEx.restype = wintypes.HWND


def virtual_screen() -> tuple[int, int, int, int]:
    """Left, top, width and height of all displays together, in physical pixels."""
    metric = user32.GetSystemMetrics
    return (
        metric(_Metric.DESKTOP_LEFT),
        metric(_Metric.DESKTOP_TOP),
        metric(_Metric.DESKTOP_WIDTH),
        metric(_Metric.DESKTOP_HEIGHT),
    )


def make_overlay(window: int) -> None:
    """Let input pass through a top-level window, keep it from taking focus, and keep it out of
    screen capture (so the model sees the screen, not the drawing)."""
    style = user32.GetWindowLongPtrW(window, _GWL_EXSTYLE)
    added = _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE | _WS_EX_TOOLWINDOW | _WS_EX_TOPMOST
    user32.SetWindowLongPtrW(window, _GWL_EXSTYLE, style | added)
    if not user32.SetWindowDisplayAffinity(window, _WDA_EXCLUDEFROMCAPTURE):
        log.warning("the drawing layer may show in screenshots: %s", ctypes.WinError(ctypes.get_last_error()))


def _window_at(x: int, y: int) -> int | None:
    """The window that input at a point reaches. A window that lets input through is not it."""
    window = user32.WindowFromPoint(wintypes.POINT(x, y))
    if window and user32.GetWindowLongPtrW(window, _GWL_EXSTYLE) & _WS_EX_TRANSPARENT:
        skip = _CWP_SKIPINVISIBLE | _CWP_SKIPTRANSPARENT
        window = user32.ChildWindowFromPointEx(user32.GetDesktopWindow(), wintypes.POINT(x, y), skip)
    return window or None


def _is_own_window(window: int | None) -> bool:
    return _process_of(window) == os.getpid()


_GW_HWNDNEXT = 2
_DWMWA_CLOAKED = 14
dwmapi = ctypes.WinDLL("dwmapi")
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]


def _takes_focus(window: int) -> bool:
    """A window the person could be working in: shown, not minimized, not a tool window, not hidden by
    the shell (a suspended Store app's window is visible but cloaked)."""
    if not user32.IsWindowVisible(window) or user32.IsIconic(window) or _is_own_window(window):
        return False
    if user32.GetWindowLongPtrW(window, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW:
        return False
    cloaked = wintypes.DWORD()
    dwmapi.DwmGetWindowAttribute(window, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
    return not cloaked.value


def _window_below(window: int) -> int | None:
    """The first window under `window` in the z-order that the person could be working in."""
    below = user32.GetWindow(window, _GW_HWNDNEXT)
    while below:
        if _takes_focus(below):
            return int(below)
        below = user32.GetWindow(below, _GW_HWNDNEXT)
    return None


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_INTEGRITY_LEVEL = 25

advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
advapi32.GetTokenInformation.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
]
advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
advapi32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)


def integrity_level(pid: int) -> int | None:
    """The process's mandatory integrity level (0x2000 medium, 0x3000 high), or None if it cannot be read."""
    process = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not process:
        return None
    token = wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            size = wintypes.DWORD()
            advapi32.GetTokenInformation(token, _TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            if not advapi32.GetTokenInformation(
                token, _TOKEN_INTEGRITY_LEVEL, buffer, size, ctypes.byref(size)
            ):
                return None
            # TOKEN_MANDATORY_LABEL starts with the SID pointer; the level is its last sub-authority.
            sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
            count = advapi32.GetSidSubAuthorityCount(sid)[0]
            return int(advapi32.GetSidSubAuthority(sid, count - 1)[0])
        finally:
            kernel32.CloseHandle(token)
    finally:
        kernel32.CloseHandle(process)


def _outranks_this_process(window: int | None) -> bool:
    """Windows drops input sent to a window of a higher integrity level (UIPI) and reports success."""
    pid = _process_of(window)
    if pid is None:
        return False
    theirs, ours = integrity_level(pid), integrity_level(os.getpid())
    return theirs is not None and ours is not None and theirs > ours


class WindowsInput:
    _focus: int | None = None

    def cursor(self) -> tuple[int, int]:
        point = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(point)):
            raise InputError("the cursor position is not available")
        return point.x, point.y

    def move(self, x: int, y: int, held: MouseButton | None) -> None:
        left = user32.GetSystemMetrics(_Metric.DESKTOP_LEFT)
        top = user32.GetSystemMetrics(_Metric.DESKTOP_TOP)
        width = user32.GetSystemMetrics(_Metric.DESKTOP_WIDTH)
        height = user32.GetSystemMetrics(_Metric.DESKTOP_HEIGHT)
        # Absolute positions run from 0 to 65535 across the whole desktop; aim at the pixel's centre.
        dx = int((x - left + 0.5) * 65536 / width)
        dy = int((y - top + 0.5) * 65536 / height)
        _send(_mouse(_Mouse.MOVE | _Mouse.ABSOLUTE | _Mouse.VIRTUALDESK, dx, dy))

    def button(self, button: MouseButton, down: bool, click_count: int) -> None:
        # SendInput works on physical buttons, so undo the "swap buttons" setting.
        if user32.GetSystemMetrics(_Metric.SWAP_BUTTON) and button is not MouseButton.MIDDLE:
            button = MouseButton.RIGHT if button is MouseButton.LEFT else MouseButton.LEFT
        _send(_mouse(_BUTTONS[button][0 if down else 1]))

    def scroll(self, down: int, right: int) -> None:
        if down:
            _send(_mouse(_Mouse.WHEEL, data=-down * WHEEL_DELTA))
        if right:
            _send(_mouse(_Mouse.HWHEEL, data=right * WHEEL_DELTA))

    def resolve(self, chord: KeyChord) -> tuple[KeyCode, ...]:
        codes: list[int] = [_MODIFIERS[m] for m in chord.modifiers]
        if isinstance(chord.key, NamedKey):
            codes.append(_NAMED[chord.key])
        elif chord.key is not None:
            # With other modifiers "S" means the S key; alone it means a capital letter.
            character = chord.key.lower() if codes else chord.key
            if len(character) != 1 or ord(character) > 0xFFFF:
                # VkKeyScanEx takes one UTF-16 unit; such characters can only be typed as text.
                raise UnmappedKeyError(f"no key types {character!r}; type it as text instead")
            thread = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
            found = user32.VkKeyScanExW(character, user32.GetKeyboardLayout(thread))
            if found == -1:
                raise UnmappedKeyError(f"the keyboard layout has no key for {character!r}")
            shift_state = found >> 8
            for bit, vk in _SHIFT_STATE_KEYS.items():
                if shift_state & bit and vk not in codes:
                    codes.append(vk)
            codes.append(found & 0xFF)
        return tuple(codes)

    def key(self, code: KeyCode, down: bool) -> None:
        flags = (_Key.EXTENDED if code in _EXTENDED else 0) | (0 if down else _Key.UP)
        _send(_keyboard(code, user32.MapVirtualKeyW(code, 0), flags))

    def type_text(self, text: str) -> None:
        encoded = text.encode("utf-16-le")
        units = [int.from_bytes(encoded[i : i + 2], "little") for i in range(0, len(encoded), 2)]
        _send(*(_keyboard(0, unit, _Key.UNICODE | up) for unit in units for up in (0, _Key.UP)))

    def owns_point(self, x: int, y: int) -> bool:
        return _is_own_window(_window_at(x, y))

    def owns_focus(self) -> bool:
        return _is_own_window(user32.GetForegroundWindow())

    def remember_focus(self) -> None:
        window = user32.GetForegroundWindow()
        if window and not _is_own_window(window):
            self._focus = window

    def restore_focus(self) -> None:
        # Allowed: this process has the foreground, the person having just clicked its window.
        # With none remembered (the person has used only this window since it opened), the window
        # under it: commands go to the desktop the person sees, not to OpenSkydive.
        if self._focus is None or not user32.IsWindow(self._focus):
            foreground = user32.GetForegroundWindow()
            self._focus = _window_below(foreground) if foreground else None
        if self._focus is not None:
            user32.SetForegroundWindow(self._focus)

    def refuses_point(self, x: int, y: int) -> bool:
        return _outranks_this_process(_window_at(x, y))

    def refuses_focus(self) -> bool:
        return _outranks_this_process(user32.GetForegroundWindow())


# Raw Input


class _RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", wintypes.DWORD),
        ("dwSize", wintypes.DWORD),
        ("hDevice", wintypes.HANDLE),
        ("wParam", wintypes.WPARAM),
    ]


class _RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", wintypes.USHORT),
        ("ulButtons", wintypes.ULONG),
        ("ulRawButtons", wintypes.ULONG),
        ("lLastX", wintypes.LONG),
        ("lLastY", wintypes.LONG),
        ("ulExtraInformation", wintypes.ULONG),
    ]


class _RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", wintypes.USHORT),
        ("Flags", wintypes.USHORT),
        ("Reserved", wintypes.USHORT),
        ("VKey", wintypes.USHORT),
        ("Message", wintypes.UINT),
        ("ExtraInformation", wintypes.ULONG),
    ]


class _RawUnion(ctypes.Union):
    _fields_ = [("mouse", _RAWMOUSE), ("keyboard", _RAWKEYBOARD)]


class _RAWINPUT(ctypes.Structure):
    _fields_ = [("header", _RAWINPUTHEADER), ("data", _RawUnion)]


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wintypes.USHORT),
        ("usUsage", wintypes.USHORT),
        ("dwFlags", wintypes.DWORD),
        ("hwndTarget", wintypes.HWND),
    ]


_WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WNDCLASS(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HANDLE),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HANDLE),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]  # fmt: skip
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
user32.GetRawInputData.argtypes = [
    wintypes.LPARAM, wintypes.UINT, wintypes.LPVOID, ctypes.POINTER(wintypes.UINT), wintypes.UINT,
]  # fmt: skip
user32.GetRawInputData.restype = wintypes.UINT
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]

HWND_MESSAGE = -3
RID_INPUT = 0x1000_0003
RIDEV_INPUTSINK = 0x0000_0100
GENERIC_DESKTOP_PAGE = 1


class _Usage(IntEnum):
    MOUSE = 2
    KEYBOARD = 6


class _Message(IntEnum):
    DESTROY = 0x0002
    CLOSE = 0x0010
    INPUT = 0x00FF
    HOTKEY = 0x0312


class _HotKey(IntFlag):
    ALT = 0x0001
    CONTROL = 0x0002
    NO_REPEAT = 0x4000


class _RawButton(IntFlag):
    """The low half of RAWMOUSE.ulButtons."""

    LEFT_DOWN = 0x0001
    LEFT_UP = 0x0002
    RIGHT_DOWN = 0x0004
    RIGHT_UP = 0x0008
    MIDDLE_DOWN = 0x0010
    MIDDLE_UP = 0x0020
    BACK_DOWN = 0x0040
    BACK_UP = 0x0080
    FORWARD_DOWN = 0x0100
    FORWARD_UP = 0x0200
    WHEEL = 0x0400
    HWHEEL = 0x0800

    ANY_DOWN = LEFT_DOWN | RIGHT_DOWN | MIDDLE_DOWN | BACK_DOWN | FORWARD_DOWN
    ANY_UP = LEFT_UP | RIGHT_UP | MIDDLE_UP | BACK_UP | FORWARD_UP
    ANY_WHEEL = WHEEL | HWHEEL


class WindowsActivityMonitor:
    """A hidden window on its own thread. Ctrl+Alt+Backspace stops the model from anywhere."""

    def __init__(self) -> None:
        self._window: int | None = None
        self._ready = threading.Event()
        self._error: OSError | None = None
        self._thread: threading.Thread | None = None

    def start(self, on_action: OnUserAction, on_stop: OnStop) -> None:
        self._thread = threading.Thread(
            target=self._run, args=(on_action, on_stop), name="activity", daemon=True
        )
        self._thread.start()
        self._ready.wait()
        if self._error is not None:
            raise InputError("cannot watch for user input") from self._error

    def close(self) -> None:
        if self._window is not None:
            user32.PostMessageW(self._window, _Message.CLOSE, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self, on_action: OnUserAction, on_stop: OnStop) -> None:
        def handle(window: int, message: int, wparam: int, lparam: int) -> int:
            if message == _Message.INPUT:
                for action in _read_raw_input(lparam):
                    on_action(action)
            elif message == _Message.HOTKEY:
                on_stop()
            elif message == _Message.DESTROY:
                user32.PostQuitMessage(0)
            return int(user32.DefWindowProcW(window, message, wparam, lparam))

        procedure = _WNDPROC(handle)
        try:
            self._window = self._create_window(procedure)
        except OSError as error:
            self._error = error
            return
        finally:
            self._ready.set()
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            user32.DispatchMessageW(ctypes.byref(message))

    def _create_window(self, procedure: Any) -> int:
        instance = kernel32.GetModuleHandleW(None)
        name = f"OpenSkydiveActivity{id(self)}"
        window_class = _WNDCLASS(lpfnWndProc=procedure, hInstance=instance, lpszClassName=name)
        if not user32.RegisterClassW(ctypes.byref(window_class)):
            raise ctypes.WinError(ctypes.get_last_error())
        window = user32.CreateWindowExW(0, name, name, 0, 0, 0, 0, 0, HWND_MESSAGE, None, instance, None)
        if not window:
            raise ctypes.WinError(ctypes.get_last_error())
        devices = (_RAWINPUTDEVICE * len(_Usage))(
            *(_RAWINPUTDEVICE(GENERIC_DESKTOP_PAGE, usage, RIDEV_INPUTSINK, window) for usage in _Usage)
        )
        if not user32.RegisterRawInputDevices(devices, len(_Usage), ctypes.sizeof(_RAWINPUTDEVICE)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not user32.RegisterHotKey(window, 1, _HotKey.CONTROL | _HotKey.ALT | _HotKey.NO_REPEAT, Vk.BACK):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(window)


_RI_KEY_BREAK = 0x01


def key_actions(flags: int, extra_information: int) -> list[UserAction]:
    """A key press is the person acting; its release is not. The Enter that sent a request is let go
    after the model's first screenshot, and counting it would cancel the first command."""
    if extra_information == EVENT_TAG or flags & _RI_KEY_BREAK:
        return []
    return [UserAction.KEY]


def _read_raw_input(handle: int) -> list[UserAction]:
    raw = _RAWINPUT()
    size = wintypes.UINT(ctypes.sizeof(raw))
    header = ctypes.sizeof(_RAWINPUTHEADER)
    if user32.GetRawInputData(handle, RID_INPUT, ctypes.byref(raw), ctypes.byref(size), header) in (
        0,
        0xFFFF_FFFF,
    ):
        return []
    if raw.header.dwType == _InputType.KEYBOARD:
        return key_actions(raw.data.keyboard.Flags, raw.data.keyboard.ExtraInformation)
    if raw.header.dwType != _InputType.MOUSE or raw.data.mouse.ulExtraInformation == EVENT_TAG:
        return []
    mouse = raw.data.mouse
    flags = mouse.ulButtons & 0xFFFF
    actions = [UserAction.POINTER_BUTTON] * (flags & _RawButton.ANY_DOWN).bit_count()
    actions += [UserAction.POINTER_RELEASE] * (flags & _RawButton.ANY_UP).bit_count()
    if flags & _RawButton.ANY_WHEEL:
        actions.append(UserAction.WHEEL)
    if mouse.lLastX or mouse.lLastY:
        actions.append(UserAction.POINTER_MOVE)
    return actions
