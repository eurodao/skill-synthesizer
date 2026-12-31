from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from skill_format.skill_data import Predicate, StepDescription

from .annotation import AnnotationReport
from .perception import Keyframe, ObjectTrack
from .step_parts import ParameterCandidate, TimeRange
from .synced_demo import DemoProvenance


class SegmentIR(BaseModel):
    """A step with its description, conditions, and candidate parameters."""

    id: str
    order: int
    time_range: TimeRange
    keyframe_ids: list[str] = []
    object_track_ids: list[str] = []
    description: StepDescription
    preconditions_ir: list[Predicate] = []
    postconditions_ir: list[Predicate] = []
    parameter_candidates: list[ParameterCandidate] = []


class PerceptionIR(BaseModel):
    """Perception details used to assemble parts and evidence."""

    objects: list[ObjectTrack] = []
    keyframes: list[Keyframe] = []


class SynthesisIR(BaseModel):
    """The intermediate representation used to write a draft."""

    ir_version: Literal["0.1"] = "0.1"
    task_hint: str | None = None
    task_class: str | None = None
    segments: list[SegmentIR]
    perception: PerceptionIR = PerceptionIR()
    source: DemoProvenance
    report: AnnotationReport
