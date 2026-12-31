"""Parse, compare, and increment X.Y.Z skill versions."""

import re
from collections.abc import Iterable
from typing import Final

FIRST_VERSION: Final = "0.1.0"
VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+", re.ASCII)


def version_key(version: str) -> tuple[int, ...]:
    # A candidate with an unknown version must be checked before using an older version.
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        return (1,)
    return (0, *(int(number) for number in version.split(".")))


def version_above(versions: Iterable[str]) -> str:
    """Increment the greatest version's minor component and reset its patch component."""
    newest = max(versions, key=version_key, default=None)
    if newest is None:
        return FIRST_VERSION
    major, minor, _ = map(int, newest.split("."))
    return f"{major}.{minor + 1}.0"
