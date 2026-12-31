"""Parse the API key file without exposing any line contents."""

import re
from pathlib import Path


def read_keys(path: Path) -> dict[str, str]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError(f"{type(exc).__name__}") from None
    keys: dict[str, str] = {}
    for number, entry in enumerate(raw.split(b"\n"), 1):
        try:
            line = entry.decode("utf-8").strip()
        except UnicodeError:
            raise ValueError(f"Line {number} is not valid UTF-8") from None
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        value = value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Line {number} must use NAME=value")
        if value.startswith(("'", '"')) or value.endswith(("'", '"')):
            raise ValueError(f"Line {number} must use an unquoted value")
        if name in keys:
            raise ValueError(f"Line {number} repeats a name")
        keys[name] = value
    return keys
