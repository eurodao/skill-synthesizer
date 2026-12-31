from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from skill_format import ActionWord
from skill_format.skill_spec_parts import SafetyItem

from .known_parts import NO_PARTS, KnownParts


@dataclass(frozen=True)
class PredicateSpec:
    """A predicate and its value type."""

    name: str
    value_type: type | None  # Use None for predicates without a required value type.
    requires_value: bool = False  # When true, an operator requires a comparison value.
    description: str | None = None


class TaskDomain(Protocol):
    """Vocabulary, rules, and prompt context for a task class."""

    name: str
    @property
    def demo_short_name(self) -> str | None: ...

    def predicates(self) -> list[PredicateSpec]:
        """Return the task's predicate definitions."""
        ...

    def safety_templates(self) -> list[SafetyItem]:
        """Return fresh safety rule templates. Critical rules include a reaction."""
        ...

    def action_words(self) -> Mapping[str, ActionWord]: ...

    def with_parts(self, parts: KnownParts) -> TaskDomain: ...

    parts: KnownParts

    def prompt_context(self) -> str:
        """Return task context for model prompts."""
        ...

    def vlm_concept_seeds(self) -> list[str]:
        """Return task-specific concepts to look for in images."""
        ...

    def object_aliases(self) -> dict[str, str]:
        """Map synonymous object names to the same part type without merging an assembly with its
        components.
        """
        ...

    def applicability_categories(self) -> tuple[str, ...]:
        """Return categories used to describe and review product applicability."""
        ...

    def product_categories(self) -> tuple[str, ...]: ...

    def component_concepts(self) -> Mapping[str, Sequence[str]]:
        """Map an applicability category to names and aliases for that item."""
        ...


class NullDomain:
    """Generic domain used when no specific task domain is registered."""

    demo_short_name = None

    def __init__(self, name: str = "", parts: KnownParts = NO_PARTS) -> None:
        self.name = name
        self.parts = parts

    predicates: Callable[[], list[PredicateSpec]] = list
    safety_templates: Callable[[], list[SafetyItem]] = list
    action_words: Callable[[], Mapping[str, ActionWord]] = dict
    prompt_context: Callable[[], str] = str
    vlm_concept_seeds: Callable[[], list[str]] = list
    object_aliases: Callable[[], dict[str, str]] = dict
    applicability_categories: Callable[[], tuple[str, ...]] = tuple
    product_categories: Callable[[], tuple[str, ...]] = tuple
    component_concepts: Callable[[], Mapping[str, Sequence[str]]] = dict

    def with_parts(self, parts: KnownParts) -> NullDomain:
        return NullDomain(self.name, replace(NO_PARTS, language=parts.language))
