"""Turning the person's speech into the text of a request."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from openskydive.protocol.video import AUDIO_SAMPLE_BYTES

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

log = logging.getLogger(__name__)


class SpeechError(RuntimeError):
    pass


class Transcriber(Protocol):
    async def transcribe(self, pcm: bytes) -> str:
        """Words in 16 kHz mono signed 16-bit speech; empty when there are none."""
        ...


@dataclass(frozen=True, slots=True)
class WhisperSettings:
    model: str
    """A Whisper model name such as `small` or `large-v3-turbo`, or a local directory."""
    device: str = "auto"
    """`cpu`, `cuda` or `auto`."""
    compute: str = "default"
    """Number format, such as `int8` (faster on a CPU) or `float16`; `default` keeps the model's own."""


class WhisperTranscriber:
    """Whisper on this machine (faster-whisper). One recognition at a time: they share the model."""

    def __init__(self, model: WhisperModel) -> None:
        self._model = model
        self._lock = asyncio.Lock()

    @classmethod
    async def load(cls, settings: WhisperSettings) -> WhisperTranscriber:
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise SpeechError("speech needs the speech extra: pip install 'openskydive[speech]'") from error
        log.info("loading speech model %s on %s", settings.model, settings.device)
        # The first use downloads the model, so this can take minutes.
        model = await asyncio.to_thread(
            WhisperModel, settings.model, device=settings.device, compute_type=settings.compute
        )
        return cls(model)

    async def transcribe(self, pcm: bytes) -> str:
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % AUDIO_SAMPLE_BYTES], "<i2")
        audio = samples.astype(np.float32) / 32_768
        async with self._lock:
            return await asyncio.to_thread(self._recognize, audio)

    def _recognize(self, audio: np.ndarray) -> str:
        # Leaves out silence, where Whisper otherwise tends to make up words.
        segments, _ = self._model.transcribe(audio, vad_filter=True, condition_on_previous_text=False)
        return " ".join(segment.text.strip() for segment in segments).strip()
