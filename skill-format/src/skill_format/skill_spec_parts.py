"""Shared SkillSpec types for drafts, synthesis, and review."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, WithJsonSchema, model_validator

from .skill_data import Origin, Predicate


class SafetyReaction(StrEnum):
    STOP = "stop"
    PAUSE = "pause"
    ALERT = "alert"
    ROLLBACK = "rollback"
    SKIP = "skip"
    REQUEST_PERSON = "request_person"


class SafetyLimit(BaseModel):
    """Numeric safety limits."""

    quantity: str
    max: float
    min: float | None = None
    unit: str | None = None


class SafetyItem(BaseModel):
    """A safety rule. Critical rules require a reaction. The trigger uses the standard predicate format."""

    id: str
    rule: str
    type: Literal["prohibition", "limit", "reaction", "ppe", "environment"]
    severity: Literal["info", "warning", "critical"]
    trigger: Predicate | None = None
    limit: SafetyLimit | None = None
    reaction: Annotated[
        SafetyReaction, WithJsonSchema({"enum": list(SafetyReaction), "type": "string"})
    ] | None = Field(default=None, title="Reaction")
    origin: Origin
    confirmed_by: str | None = None
    confirmed_at: str | None = None

    @model_validator(mode="after")
    def _validate_rule(self) -> SafetyItem:
        if self.trigger is not None and "check" not in self.trigger:
            raise ValueError("The trigger requires a check")
        if self.severity == "critical" and self.reaction is None:
            raise ValueError(f"the critical safety rule {self.id!r} does not say how to react")
        return self
