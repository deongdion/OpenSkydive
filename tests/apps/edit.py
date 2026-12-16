"""A plain Windows edit control in a process of its own. Prints its text whenever it changes.

Tk loses some characters above ASCII that arrive as Unicode key strokes, so it cannot judge them.
"""

from __future__ import annotations

import ctypes
import json
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32")
user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
user32.CreateWindowExW.restype = wintypes.HWND
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.DestroyWindow.argtypes = [wintypes.HWND]

TOPMOST, POPUP, VISIBLE, MULTILINE = 0x8, 0x8000_0000, 0x1000_0000, 0x4
BOX = (60, 60, 600, 200)

window = user32.CreateWindowExW(
    TOPMOST, "EDIT", "", POPUP | VISIBLE | MULTILINE, *BOX, None, None, None, None
)
print(json.dumps({"kind": "ready", "text": BOX}), flush=True)
message, buffer, shown = wintypes.MSG(), ctypes.create_unicode_buffer(4096), ""
end = time.monotonic() + 60
while time.monotonic() < end:
    while user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
        user32.TranslateMessage(ctypes.byref(message))
        user32.DispatchMessageW(ctypes.byref(message))
    user32.GetWindowTextW(window, buffer, len(buffer))
    if buffer.value != shown:
        shown = buffer.value
        print(json.dumps({"kind": "text", "value": shown}), flush=True)
    time.sleep(0.01)
user32.DestroyWindow(window)
