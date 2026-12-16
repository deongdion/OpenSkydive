"""Key names shared by both sides, independent of any operating system."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Modifier(StrEnum):
    CTRL = "ctrl"
    SHIFT = "shift"
    ALT = "alt"
    META = "meta"


class NamedKey(StrEnum):
    ENTER = "enter"
    TAB = "tab"
    ESCAPE = "escape"
    SPACE = "space"
    BACKSPACE = "backspace"
    DELETE = "delete"
    INSERT = "insert"
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    HOME = "home"
    END = "end"
    PAGE_UP = "pageup"
    PAGE_DOWN = "pagedown"
    CAPS_LOCK = "capslock"
    PRINT_SCREEN = "printscreen"
    F1 = "f1"
    F2 = "f2"
    F3 = "f3"
    F4 = "f4"
    F5 = "f5"
    F6 = "f6"
    F7 = "f7"
    F8 = "f8"
    F9 = "f9"
    F10 = "f10"
    F11 = "f11"
    F12 = "f12"


# Spellings other tools use (xdotool, browsers) for the names above.
_KEY_ALIASES: dict[str, NamedKey] = {
    "return": NamedKey.ENTER,
    "kpenter": NamedKey.ENTER,
    "esc": NamedKey.ESCAPE,
    "del": NamedKey.DELETE,
    "prior": NamedKey.PAGE_UP,
    "pgup": NamedKey.PAGE_UP,
    "next": NamedKey.PAGE_DOWN,
    "pgdn": NamedKey.PAGE_DOWN,
    "arrowup": NamedKey.UP,
    "arrowdown": NamedKey.DOWN,
    "arrowleft": NamedKey.LEFT,
    "arrowright": NamedKey.RIGHT,
    "print": NamedKey.PRINT_SCREEN,
}
_MODIFIER_ALIASES: dict[str, Modifier] = {
    "control": Modifier.CTRL,
    "option": Modifier.ALT,
    "cmd": Modifier.META,
    "command": Modifier.META,
    "super": Modifier.META,
    "win": Modifier.META,
    "windows": Modifier.META,
}
# Punctuation spelled out, as xdotool does.
_CHARACTER_NAMES: dict[str, str] = {
    "plus": "+",
    "minus": "-",
    "equal": "=",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "semicolon": ";",
    "apostrophe": "'",
    "grave": "`",
    "bracketleft": "[",
    "bracketright": "]",
}


class KeyParseError(ValueError):
    def __init__(self, text: str) -> None:
        super().__init__(f"unknown key or key combination: {text!r}")


def _normalize(token: str) -> str:
    return token.strip().lower().replace("_", "")


def _modifier(token: str) -> Modifier | None:
    name = _normalize(token)
    # xdotool distinguishes sides (Control_L, shift_r); the side does not matter here.
    for candidate in (name, name.removesuffix("l"), name.removesuffix("r")):
        if candidate in _MODIFIER_ALIASES:
            return _MODIFIER_ALIASES[candidate]
        if candidate in set(Modifier):
            return Modifier(candidate)
    return None


@dataclass(frozen=True, slots=True)
class KeyChord:
    """Modifiers plus at most one other key. `key` is a name or a single character."""

    modifiers: tuple[Modifier, ...] = ()
    key: NamedKey | str | None = None

    @classmethod
    def parse(cls, text: str) -> KeyChord:
        if len(text) == 1:
            return cls(key=text)
        # A trailing "++" means "modifier and the plus key".
        tokens = [*text[:-2].split("+"), "+"] if text.endswith("++") else text.split("+")
        modifiers: list[Modifier] = []
        key: NamedKey | str | None = None
        for token in tokens:
            modifier = _modifier(token)
            if modifier is not None:
                if modifier not in modifiers:
                    modifiers.append(modifier)
                continue
            if key is not None:
                raise KeyParseError(text)
            key = cls._parse_key(token, text)
        if key is None and not modifiers:
            raise KeyParseError(text)
        return cls(tuple(modifiers), key)

    @staticmethod
    def _parse_key(token: str, text: str) -> NamedKey | str:
        stripped = token.strip()
        if len(stripped) == 1:
            return stripped
        name = _normalize(token)
        if name in set(NamedKey):
            return NamedKey(name)
        if name in _KEY_ALIASES:
            return _KEY_ALIASES[name]
        if name in _CHARACTER_NAMES:
            return _CHARACTER_NAMES[name]
        raise KeyParseError(text)

    def __str__(self) -> str:
        parts = [str(m) for m in self.modifiers]
        if self.key is not None:
            parts.append(str(self.key))
        return "+".join(parts)
