from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from skill_format.skill_data import Predicate

from .step_parts import ParameterCandidate


class StepAnnotation(BaseModel):
    """Conditions and parameters inferred for one step."""

    step_id: str
    preconditions: list[Predicate] = []
    postconditions: list[Predicate] = []
    parameter_candidates: list[ParameterCandidate] = []


class AnnotationBundle(BaseModel):
    annotation_version: Literal["0.1"] = "0.1"
    per_step: list[StepAnnotation]


class AnnotationReport(BaseModel):
    """Annotation issues that may need review."""

    dropped: list[str] = []
    low_confidence: list[str] = []
