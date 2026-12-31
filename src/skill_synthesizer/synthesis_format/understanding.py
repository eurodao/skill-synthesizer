from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict
from skill_format.skill_data import InstanceHint, StepDescription


class SemanticFingerprint(BaseModel):
    """Semantic identity of a step. Object and action are matching keys, while purpose and evidence
    explain the match.
    """

    model_config = ConfigDict(frozen=True)

    object: str
    action: str
    purpose: str
    evidence_refs: tuple[str, ...] = ()


def _visible_count(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


ReleaseCount = Annotated[int | None, BeforeValidator(_visible_count)]


class StepUnderstanding(BaseModel):
    """Interpretation of one numbered step."""

    model_config = ConfigDict(frozen=True)

    step_id: str
    fingerprint: SemanticFingerprint
    # Leave the release count unset unless it can be seen in the recording.
    release_count: ReleaseCount = None
    # Whether this segment continues the same operation on the same physical part.
    continues_previous: bool = False


class CausalDependency(BaseModel):
    """A proposed dependency between an earlier step and a later one, with a rationale."""

    model_config = ConfigDict(frozen=True)

    cause: str
    effect: str
    rationale: str | None = None


class CrossModalContradiction(BaseModel):
    """Conflicting evidence for a step or for the whole skill. A reviewer can resolve it."""

    model_config = ConfigDict(frozen=True)

    description: str
    step_id: str | None = None
    evidence_refs: tuple[str, ...] = ()


class TargetObject(BaseModel):
    """Suggested product applicability, with a task-specific category and supporting clues."""

    model_config = ConfigDict(frozen=True)

    category: str | None = None
    instance_hints: tuple[InstanceHint, ...] = ()
    layout_style: str | None = None
    distinguishing_features: tuple[str, ...] = ()


class SkillUnderstanding(BaseModel):
    """A proposed instance clue. Provenance and confirmation are added when it is saved."""

    model_config = ConfigDict(frozen=True)

    understanding_version: Literal["0.1"] = "0.1"

    goal: StepDescription
    causal_dependencies: tuple[CausalDependency, ...] = ()
    essential_attributes: tuple[str, ...] = ()  # Characteristics required to repeat the skill.
    incidental_attributes: tuple[str, ...] = ()  # Details incidental to this demonstration.
    contradictions: tuple[CrossModalContradiction, ...] = ()

    target_object: TargetObject | None = None

    steps: tuple[StepUnderstanding, ...] = ()
