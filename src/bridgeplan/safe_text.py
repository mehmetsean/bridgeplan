"""One helper for text that comes from the user and goes into a message."""

import unicodedata

LIMIT = 80
HIDDEN = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def escape_char(char: str) -> str:
    if unicodedata.category(char) not in HIDDEN:
        return char
    code = ord(char)
    return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


def shown(value: object, limit: int = LIMIT) -> str:
    """Cut to limit characters, then escape control and hidden characters."""
    text = str(value)
    out = "".join(escape_char(c) for c in text[:limit])
    return out + "..." if len(text) > limit else out
