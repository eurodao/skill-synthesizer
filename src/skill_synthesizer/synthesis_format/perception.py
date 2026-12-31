from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from skill_format.skill_data import StepDescription

from .step_parts import TimeRange


class ObjectTrack(BaseModel):
    """An object track with an obj-N identifier."""

    track_id: str
    label: str
    category: str | None = None
    normalized_name: str | None = None
    detected: bool = True
    confidence: float | None = None


class Keyframe(BaseModel):
    """A keyframe that may reference a step."""

    id: str
    frame_idx: int
    t_rel: float
    uri: str | None = None
    step_id: str | None = None


class Segment(BaseModel):
    """A numbered segment and its keyframe and object track references."""

    id: str
    order: int
    time_range: TimeRange
    keyframe_ids: list[str] = []
    object_track_ids: list[str] = []
    description: StepDescription | None = None


class Segmentation(BaseModel):
    segments: list[Segment]
    objects: list[ObjectTrack]
    keyframes: list[Keyframe]
    warnings: list[str] = []


class PerceptionSegmentation(Segmentation):
    perception_version: Literal["0.1"] = "0.1"


class NarrationSegment(BaseModel):
    """An interval classified as narration, kept as review evidence. A gap without a proposed segment
    has no candidate ID.
    """

    candidate_id: str | None
    kind: Literal["action", "narration", "unproposed"]
    time_range: TimeRange
    what: str
    action: str
    object: str


class ReasonSegmentation(Segmentation):
    perception_version: Literal["0.2"] = "0.2"
    narration_segments: list[NarrationSegment] = []
    candidate_steps: dict[str, str | None] = {}
