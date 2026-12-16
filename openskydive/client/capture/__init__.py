"""Screen capture. `open_screen` picks the fastest method that works for the display."""

import logging
import sys

from .base import CapturedImage, CaptureError, ScreenSource
from .portable import PortableScreenSource

__all__ = ["CaptureError", "CapturedImage", "ScreenSource", "open_screen"]

log = logging.getLogger(__name__)


def open_screen(fps: int, display: int) -> ScreenSource:
    portable = PortableScreenSource(fps, display)
    if sys.platform == "win32":
        from .windows import DuplicationScreenSource

        try:
            source = DuplicationScreenSource(fps, portable.region)
        except CaptureError as error:
            log.info("falling back to the portable screen capture: %s", error)
        else:
            portable.close()
            return source
    return portable
