from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Role(StrEnum):
    """Inference roles for vision-language and text-only models."""

    VLM = "vlm"
    LLM = "llm"


class Stage(StrEnum):
    PERCEIVE = "perceive"
    ANNOTATE = "annotate"
    REASON = "reason"


# A stage with no role uses its stage override or the default.
STAGE_ROLES: dict[str, str | None] = {
    Stage.PERCEIVE.value: Role.VLM.value,
    Stage.REASON.value: None,
    Stage.ANNOTATE.value: Role.LLM.value,
}


@dataclass(frozen=True)
class Frame:
    """A frame whose image data is available at its URI."""

    uri: str
    frame_idx: int
    t_rel: float


@dataclass(frozen=True)
class VideoClip:
    """A pre-cut video clip referenced by URI. The start and end times are seconds on the demonstration
    timeline.
    """

    uri: str
    t_start: float
    t_end: float


@dataclass(frozen=True)
class InferResult:
    """Text and provenance from an inference call."""

    text: str
    model: str
    backend: str
    confidence: float | None = None
    raw: dict[str, object] = field(default_factory=dict)
