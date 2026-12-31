from __future__ import annotations

from pydantic import BaseModel

MAX_NL_LEN = 500


def clean_text(text: str) -> str:
    return (text or "").strip()[:MAX_NL_LEN]


class TimeRange(BaseModel):
    """Start and end times in seconds relative to the start of the demonstration."""

    start: float
    end: float


class ParameterCandidate(BaseModel):
    """A proposed parameter whose value becomes the default in the draft."""

    name: str
    value: float | int | str | bool
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    safety_ref: str | None = None
    support: float | None = None
