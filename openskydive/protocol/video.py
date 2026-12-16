"""Binary messages: a fixed header followed by the payload."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, Final

MAX_BINARY_BYTES: Final = 32 * 1024 * 1024
MAX_DISPLAY_EDGE: Final = 16_384
"""Longest display edge a client may report (an 8K display is 7680)."""
AUDIO_RATE: Final = 16_000
"""Samples per second of speech: mono, signed 16-bit little-endian. What speech recognition expects."""
AUDIO_SAMPLE_BYTES: Final = 2
MAX_SPEECH_SECONDS: Final = 120
MAX_SPEECH_BYTES: Final = AUDIO_RATE * AUDIO_SAMPLE_BYTES * MAX_SPEECH_SECONDS


class BinaryKind(IntEnum):
    KEYFRAME = 1
    """H.264 access unit that can be decoded on its own. Colours are BT.709 with limited range."""
    DELTA_FRAME = 2
    """H.264 access unit that needs the frames before it."""
    UNCHANGED = 3
    """No payload: the screen still looks like the previous frame."""
    INSPECTION = 4
    """Lossless PNG answering the `inspect` command whose id follows the header."""
    AUDIO = 5
    """A piece of the person's speech, while they speak."""

    @property
    def is_frame(self) -> bool:
        return self in (BinaryKind.KEYFRAME, BinaryKind.DELTA_FRAME, BinaryKind.UNCHANGED)


class BinaryFormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class FrameMessage:
    kind: BinaryKind
    sequence: int
    captured_at_us: int
    """Client clock. The picture shows everything that happened before this moment."""
    width: int
    height: int
    payload: bytes = b""

    _HEADER: ClassVar[struct.Struct] = struct.Struct(">BIQHH")

    def pack(self) -> bytes:
        header = self._HEADER.pack(self.kind, self.sequence, self.captured_at_us, self.width, self.height)
        return header + self.payload

    @classmethod
    def unpack(cls, data: bytes) -> FrameMessage:
        try:
            kind, sequence, captured_at_us, width, height = cls._HEADER.unpack_from(data)
            message = cls(BinaryKind(kind), sequence, captured_at_us, width, height, data[cls._HEADER.size :])
        except (struct.error, ValueError) as error:
            raise BinaryFormatError("malformed frame message") from error
        if not message.kind.is_frame or (message.kind is BinaryKind.UNCHANGED) != (not message.payload):
            raise BinaryFormatError("frame payload does not match its kind")
        return message


@dataclass(frozen=True, slots=True)
class InspectionMessage:
    command_id: str
    png: bytes

    _HEADER: ClassVar[struct.Struct] = struct.Struct(">BB")

    def pack(self) -> bytes:
        encoded = self.command_id.encode()
        return self._HEADER.pack(BinaryKind.INSPECTION, len(encoded)) + encoded + self.png

    @classmethod
    def unpack(cls, data: bytes) -> InspectionMessage:
        try:
            kind, length = cls._HEADER.unpack_from(data)
            start = cls._HEADER.size
            command_id = data[start : start + length].decode()
        except (struct.error, UnicodeDecodeError) as error:
            raise BinaryFormatError("malformed inspection message") from error
        png = data[start + length :]
        if kind != BinaryKind.INSPECTION or len(command_id) == 0 or not png:
            raise BinaryFormatError("malformed inspection message")
        return cls(command_id, png)


@dataclass(frozen=True, slots=True)
class AudioMessage:
    """Piece `sequence` (from 0) of the speech that becomes request `revision`."""

    revision: int
    sequence: int
    pcm: bytes

    _HEADER: ClassVar[struct.Struct] = struct.Struct(">BII")

    def pack(self) -> bytes:
        return self._HEADER.pack(BinaryKind.AUDIO, self.revision, self.sequence) + self.pcm

    @classmethod
    def unpack(cls, data: bytes) -> AudioMessage:
        try:
            kind, revision, sequence = cls._HEADER.unpack_from(data)
        except struct.error as error:
            raise BinaryFormatError("malformed audio message") from error
        pcm = data[cls._HEADER.size :]
        if kind != BinaryKind.AUDIO or revision < 1 or not pcm or len(pcm) % AUDIO_SAMPLE_BYTES:
            raise BinaryFormatError("malformed audio message")
        return cls(revision, sequence, pcm)


BinaryMessage = FrameMessage | InspectionMessage | AudioMessage


def unpack_binary(data: bytes) -> BinaryMessage:
    match data[:1]:
        case b"\x04":
            return InspectionMessage.unpack(data)
        case b"\x05":
            return AudioMessage.unpack(data)
    return FrameMessage.unpack(data)
