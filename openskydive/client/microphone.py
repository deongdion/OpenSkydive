"""The person's microphone, for spoken requests."""

from __future__ import annotations

import logging
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from openskydive.protocol.video import AUDIO_RATE, AUDIO_SAMPLE_BYTES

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


class RecordedSpeech:
    """A WAV file (16 kHz, mono, 16-bit) spoken into the session in real time, instead of a microphone.
    `on_end` is called on the audio thread when the file is over."""

    def __init__(self, path: Path, on_end: Callable[[], None]) -> None:
        try:
            with wave.open(str(path), "rb") as file:
                shape = (file.getframerate(), file.getnchannels(), file.getsampwidth())
                self._pcm = file.readframes(file.getnframes())
        except (OSError, wave.Error, EOFError) as error:
            raise MicrophoneError(f"cannot read {path}: {error}") from error
        if shape != (AUDIO_RATE, 1, AUDIO_SAMPLE_BYTES):
            raise MicrophoneError(f"{path} must be {AUDIO_RATE} Hz, mono, 16-bit; it is {shape}")
        self._on_end = on_end
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, on_sound: OnSound) -> None:
        self._stopped.clear()
        self._thread = threading.Thread(target=self._play, args=(on_sound,), name="recorded-speech")
        self._thread.start()

    def _play(self, on_sound: OnSound) -> None:
        piece = int(AUDIO_RATE * _PIECE_SECONDS) * AUDIO_SAMPLE_BYTES
        for start in range(0, len(self._pcm), piece):
            if self._stopped.wait(_PIECE_SECONDS):
                return
            on_sound(self._pcm[start : start + piece])
        self._on_end()

    def stop(self) -> None:
        self._stopped.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join()
