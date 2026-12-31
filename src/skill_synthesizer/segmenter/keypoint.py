from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float
    y: float
    confidence: float | None = None
