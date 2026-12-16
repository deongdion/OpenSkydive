"""Mouse and keyboard, one module per operating system."""

import sys

from openskydive.protocol.messages import Platform

from .base import ActivityMonitor, InputBackend, InputError, UnmappedKeyError

__all__ = [
    "ActivityMonitor",
    "InputBackend",
    "InputError",
    "UnmappedKeyError",
    "current_platform",
    "open_desktop",
    "prepare_process",
]


def current_platform() -> Platform:
    return {"win32": Platform.WINDOWS, "darwin": Platform.MACOS}.get(sys.platform, Platform.OTHER)


def prepare_process() -> None:
    """Call before any window exists."""
    if sys.platform == "win32":
        from .windows import make_dpi_aware

        make_dpi_aware()


def open_desktop() -> tuple[InputBackend, ActivityMonitor]:
    if sys.platform == "win32":
        from .windows import WindowsActivityMonitor, WindowsInput

        return WindowsInput(), WindowsActivityMonitor()
    if sys.platform == "darwin":
        from .macos import MacActivityMonitor, MacInput

        return MacInput(), MacActivityMonitor()
    raise InputError(f"controlling this operating system is not supported: {sys.platform}")
