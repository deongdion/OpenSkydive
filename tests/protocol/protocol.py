import pytest
from pydantic import ValidationError

from openskydive.protocol.commands import Click, Inspect, Move, Point, PressKey, ReadCursor, Scroll, TypeText
from openskydive.protocol.geometry import ImageLimits, Size
from openskydive.protocol.keys import KeyChord, KeyParseError, Modifier, NamedKey
from openskydive.protocol.messages import CommandBegin, decode_server, encode_server
from openskydive.protocol.video import (
    AudioMessage,
    BinaryFormatError,
    BinaryKind,
    FrameMessage,
    InspectionMessage,
    unpack_binary,
)

LIMITS = ImageLimits(max_edge=2576, max_tokens=4784, patch=28)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ctrl+s", KeyChord((Modifier.CTRL,), "s")),
        ("ctrl+shift+Escape", KeyChord((Modifier.CTRL, Modifier.SHIFT), NamedKey.ESCAPE)),
        ("Return", KeyChord(key=NamedKey.ENTER)),
        ("Page_Up", KeyChord(key=NamedKey.PAGE_UP)),
        ("Control_L+a", KeyChord((Modifier.CTRL,), "a")),
        ("super", KeyChord((Modifier.META,))),
        ("ctrl++", KeyChord((Modifier.CTRL,), "+")),
        ("+", KeyChord(key="+")),
        ("ctrl+plus", KeyChord((Modifier.CTRL,), "+")),
        ("shift+Tab", KeyChord((Modifier.SHIFT,), NamedKey.TAB)),
    ],
)
def test_key_chords(text: str, expected: KeyChord) -> None:
    assert KeyChord.parse(text) == expected


@pytest.mark.parametrize("text", ["", "a+b", "ctrl+nope", "hello"])
def test_bad_key_chords(text: str) -> None:
    with pytest.raises(KeyParseError):
        KeyChord.parse(text)
    with pytest.raises(ValidationError):
        PressKey(chord=text)


@pytest.mark.parametrize("source", [Size(2560, 1440), Size(3840, 2160), Size(1440, 2560), Size(1366, 768)])
def test_fit_is_the_largest_accepted_size(source: Size) -> None:
    fitted = LIMITS.fit(source)
    assert LIMITS.accepts(fitted)
    assert fitted.width % 2 == fitted.height % 2 == 0
    if fitted.width + 2 <= source.width:
        wider = Size(fitted.width + 2, round(source.height * (fitted.width + 2) / source.width / 2) * 2)
        assert not LIMITS.accepts(wider)
    else:
        assert fitted == source


def test_binary_round_trip() -> None:
    frame = FrameMessage(BinaryKind.KEYFRAME, 7, 123_456_789_012, 2560, 1440, b"\0\0\0\1")
    inspection = InspectionMessage("cmd-1", b"png")
    assert unpack_binary(frame.pack()) == frame
    assert unpack_binary(inspection.pack()) == inspection


@pytest.mark.parametrize("data", [b"", b"\x01", b"\x04\x05ab", b"\x09" + b"\0" * 20, b"\x01" + b"\0" * 16])
def test_bad_binary(data: bytes) -> None:
    with pytest.raises(BinaryFormatError):
        unpack_binary(data)


def test_unknown_message_is_rejected() -> None:
    with pytest.raises(ValidationError):
        decode_server('{"type":"shell.run","text":"x"}')


@pytest.mark.parametrize(
    "command",
    [
        Move(to=Point(x=1, y=2)),
        Click(count=2, at=Point(x=3, y=4), modifiers=(Modifier.CTRL,)),
        Scroll(down=-3),
        PressKey(chord="ctrl+s"),
        TypeText(),
        ReadCursor(),
        Inspect(top_left=Point(x=0, y=0), bottom_right=Point(x=9, y=9)),
    ],
)
def test_commands_round_trip(command: object) -> None:
    message = CommandBegin(command_id="a", batch_id="b", revision=1, seen_frame=3, command=command)
    assert decode_server(encode_server(message)) == message


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        decode_server('{"type":"turn.started","surprise":1}')


def test_audio_round_trip() -> None:
    message = AudioMessage(revision=3, sequence=7, pcm=b"\x01\x00\xff\x7f")
    assert unpack_binary(message.pack()) == message


@pytest.mark.parametrize(
    "data",
    [
        AudioMessage(3, 0, b"\x01").pack(),  # half a sample
        AudioMessage(3, 0, b"").pack(),
        AudioMessage(0, 0, b"\x00\x00").pack(),  # revisions start at 1
        bytes([BinaryKind.AUDIO, 0]),
    ],
)
def test_malformed_audio_is_refused(data: bytes) -> None:
    with pytest.raises(BinaryFormatError):
        unpack_binary(data)


def test_limits_can_be_lowered_to_a_screenshot_size() -> None:
    from openskydive.protocol.geometry import ImageLimits, Size

    model = ImageLimits(max_edge=2576, max_tokens=4784, patch=28)
    hd = model.within(Size(1920, 1080))
    assert hd.max_tokens == 69 * 39 and hd.max_edge == 1932
    # A 1440p screen is sent at about 1080p, rounded up to the model's 28-pixel patches.
    assert hd.fit(Size(2560, 1440)) == Size(1932, 1086)
    assert model.within(Size(4000, 3000)) == model  # Never above what the model takes.
