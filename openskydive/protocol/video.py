"""Binary messages: a fixed header followed by the payload."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, Final

MAX_BINARY_BYTES: Final = 32 * 1024 * 1024
MAX_DISPLAY_EDGE: Final = 16_384
"""Longest display edge a client may report (an 8K display is 7680)."""


class BinaryKind(IntEnum):
    KEYFRAME = 1
    """H.264 access unit that can be decoded on its own. Colours are BT.709 with limited range."""
    DELTA_FRAME = 2
    """H.264 access unit that needs the frames before it."""
    UNCHANGED = 3
    """No payload: the screen still looks like the previous frame."""
    INSPECTION = 4
    """Lossless PNG answering the `inspect` command whose id follows the header."""

    @property
    def is_frame(self) -> bool:
        return self is not BinaryKind.INSPECTION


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


def unpack_binary(data: bytes) -> FrameMessage | InspectionMessage:
    if data[:1] == bytes([BinaryKind.INSPECTION]):
        return InspectionMessage.unpack(data)
    return FrameMessage.unpack(data)
