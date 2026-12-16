"""The person's microphone, for spoken requests."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from openskydive.protocol.video import AUDIO_RATE

if TYPE_CHECKING:
    import sounddevice

log = logging.getLogger(__name__)

OnSound = Callable[[bytes], None]
"""Called on the audio thread with 16 kHz mono signed 16-bit samples."""

_PIECE_SECONDS = 0.1
"""How much speech goes in one message: short, so little is left to send when the person stops."""


class MicrophoneError(RuntimeError):
    pass


class Microphone(Protocol):
    def start(self, on_sound: OnSound) -> None: ...

    def stop(self) -> None: ...


class DeviceMicrophone:
    """The system's default input device. Records only between `start` and `stop`."""

    def __init__(self) -> None:
        self._stream: sounddevice.RawInputStream | None = None

    def start(self, on_sound: OnSound) -> None:
        import sounddevice

        self.stop()

        def callback(data: memoryview, frames: int, time: object, status: sounddevice.CallbackFlags) -> None:
            if status:
                log.info("microphone: %s", status)
            on_sound(bytes(data))

        try:
            self._stream = sounddevice.RawInputStream(
                samplerate=AUDIO_RATE,
                channels=1,
                dtype="int16",
                blocksize=int(AUDIO_RATE * _PIECE_SECONDS),
                callback=callback,
            )
            self._stream.start()
        except sounddevice.PortAudioError as error:
            self._stream = None
            raise MicrophoneError(f"the microphone cannot record: {error}") from error

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()


def open_microphone() -> Microphone | None:
    """None when this client cannot record: the microphone extra is missing or there is no input."""
    try:
        import sounddevice
    except (ImportError, OSError):
        return None
    try:
        sounddevice.query_devices(kind="input")
    except (ValueError, sounddevice.PortAudioError):
        return None
    return DeviceMicrophone()
