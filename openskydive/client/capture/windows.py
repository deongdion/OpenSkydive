"""GPU screen capture through DXGI desktop duplication, using FFmpeg's `ddagrab`."""

from __future__ import annotations

import ctypes
import gc
import itertools
import sys
import uuid
from collections.abc import Iterator
from ctypes import wintypes
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import av
import av.filter

from openskydive.protocol.geometry import Rect

from ..clock import now_us
from .base import CapturedImage, CaptureError

# Windows only. This also tells type checkers on other systems to skip the rest.
assert sys.platform == "win32"

_IID_IDXGIFACTORY1 = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le


class _Slot(IntEnum):
    """Positions in the COM method tables, fixed by dxgi.h."""

    RELEASE = 2
    ADAPTER_ENUM_OUTPUTS = 7
    OUTPUT_GET_DESC = 7
    FACTORY_ENUM_ADAPTERS1 = 12


class _OutputDesc(ctypes.Structure):
    _fields_ = [
        ("device_name", wintypes.WCHAR * 32),
        ("desktop", wintypes.RECT),
        ("attached", wintypes.BOOL),
        ("rotation", ctypes.c_uint),
        ("monitor", wintypes.HMONITOR),
    ]


_ROTATION_NONE = (0, 1)


@dataclass(frozen=True, slots=True)
class _Output:
    index: int
    region: Rect
    rotated: bool


def _call(pointer: ctypes.c_void_p, slot: _Slot, *args: Any) -> int:
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    types = [type(a) if isinstance(a, ctypes._SimpleCData) else ctypes.c_void_p for a in args]
    method = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(table[slot] or 0)
    return int(method(pointer, *args))


def _first_adapter_outputs() -> Iterator[_Output]:
    """`ddagrab` uses the first adapter, so only its displays can be captured this way."""
    factory, adapter = ctypes.c_void_p(), ctypes.c_void_p()
    create = ctypes.WinDLL("dxgi").CreateDXGIFactory1
    if create(_IID_IDXGIFACTORY1, ctypes.byref(factory)) < 0:
        return
    try:
        if _call(factory, _Slot.FACTORY_ENUM_ADAPTERS1, ctypes.c_uint(0), ctypes.byref(adapter)) < 0:
            return
        try:
            index = 0
            output = ctypes.c_void_p()
            while _call(adapter, _Slot.ADAPTER_ENUM_OUTPUTS, ctypes.c_uint(index), ctypes.byref(output)) >= 0:
                desc = _OutputDesc()
                _call(output, _Slot.OUTPUT_GET_DESC, ctypes.byref(desc))
                _call(output, _Slot.RELEASE)
                r = desc.desktop
                region = Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)
                yield _Output(index, region, desc.rotation not in _ROTATION_NONE)
                index += 1
        finally:
            _call(adapter, _Slot.RELEASE)
    finally:
        _call(factory, _Slot.RELEASE)


class DuplicationScreenSource:
    def __init__(self, fps: int, region: Rect) -> None:
        output = next((o for o in _first_adapter_outputs() if o.region == region and not o.rotated), None)
        if output is None:
            raise CaptureError("this display cannot be captured with desktop duplication")
        self._region = region
        # `ddagrab` takes its first picture while it is being set up, not when it is asked for.
        self._first_picture_at: int | None = now_us()
        try:
            self._graph = av.filter.Graph()
            nodes = [
                self._graph.add("ddagrab", f"output_idx={output.index}:framerate={fps}:draw_mouse=1"),
                self._graph.add("hwdownload"),
                self._graph.add("format", "pix_fmts=bgra"),
                self._graph.add("buffersink"),
            ]
            for source, target in itertools.pairwise(nodes):
                source.link_to(target)
            self._sink = nodes[-1]
            self._graph.configure()
        except (av.FFmpegError, ValueError) as error:
            raise CaptureError(str(error)) from error

    @property
    def region(self) -> Rect:
        return self._region

    def grab(self) -> CapturedImage:
        started = self._first_picture_at or now_us()
        self._first_picture_at = None
        try:
            image = self._sink.pull()
        except av.FFmpegError as error:
            raise CaptureError(str(error)) from error
        if not isinstance(image, av.VideoFrame):
            raise CaptureError("capture returned no picture")
        return CapturedImage(image, started)

    def close(self) -> None:
        del self._sink, self._graph
        # Windows allows one duplication per display, and PyAV's graph is a reference cycle: without this it
        # would keep the display until some later collection, and reopening would fail.
        gc.collect()
