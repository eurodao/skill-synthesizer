"""Intermediate steps and objects used to assemble a draft."""

from typing import TypedDict

from skill_format.skill_data import (
    Applicability,
    DraftCount,
    Predicate,
    ReviewData,
    StepDescription,
    VideoRange,
)
from skill_format.terms import OnFailure


class ProposedGrounding(TypedDict, total=False):
    evidence_refs: list[str]
    role: dict[str, str]


class ProposedObject(TypedDict, total=False):
    """A proposed object can carry track references before its part type is known."""

    id: str
    name: str
    type: str
    origin: str
    type_id: str | None
    track_ids: list[str]
    grounding: ProposedGrounding


class ProposedStep(TypedDict, total=False):
    """A proposed step can omit its action, target, or failure policy."""

    id: str
    name: str
    description: StepDescription
    preconditions: list[Predicate]
    postconditions: list[Predicate]
    action: str | None
    target_object_id: str | None
    parameters: dict[str, object]
    video_range: VideoRange
    references: list[str]
    on_failure: OnFailure


class Proposal(TypedDict, total=False):
    """Skill proposal before version and provenance are filled in."""

    schema_version: str
    skill_id: str
    task_class: str
    name: str
    version: str
    description: dict[str, object]
    source: dict[str, object]
    demonstrated_on: list[dict[str, object]]
    applicability: Applicability
    review: ReviewData
    steps: list[ProposedStep]
    objects: list[ProposedObject]
    release_counts: list[DraftCount]
    references: list[dict[str, object]]
