from __future__ import annotations

from collections.abc import Mapping, Sequence

from skill_format import ActionWord
from skill_format.skill_spec_parts import SafetyItem
from skill_format.text_translations import draft_text

from skill_synthesizer.synthesis_error import SynthesisError
from skill_synthesizer.task_domains.known_parts import NO_PARTS, KnownParts
from skill_synthesizer.task_domains.task_domain import PredicateSpec

from .safety_rules import safety_templates

# These Boolean predicates match the task's safety rule triggers.
_DOMAIN_PREDICATES: tuple[str, ...] = (
    "powered_on",
    "powered_off",
    "esd_grounded",
    "person_in_workspace",
    "contact_live_terminal",
    "workspace_clear",
)


class ComputerTeardownDomain:
    """Task vocabulary and catalog rules for computer teardown."""

    name = "computer_teardown"
    demo_short_name = "teardown"

    def __init__(self, parts: KnownParts = NO_PARTS) -> None:
        self.parts = parts

    def with_parts(self, parts: KnownParts) -> ComputerTeardownDomain:
        return ComputerTeardownDomain(parts)

    def predicates(self) -> list[PredicateSpec]:
        """Boolean safety predicates used by this task."""
        return [PredicateSpec(name=n, value_type=bool) for n in _DOMAIN_PREDICATES]

    def safety_templates(self) -> list[SafetyItem]:
        return safety_templates(self.parts.language)

    def action_words(self) -> Mapping[str, ActionWord]:
        if not self.parts.actions or not self.parts.fasteners():
            raise SynthesisError(
                "missing_actions",
                "The catalog needs actions and fastener relationships. See --catalog examples/catalog.json",
            )
        return self.parts.actions

    def product_categories(self) -> tuple[str, ...]:
        return ("motherboard", *self.parts.product_families)

    def prompt_context(self) -> str:
        """Task context for reasoning prompts."""
        return draft_text(self.name, self.parts.language)

    def vlm_concept_seeds(self) -> list[str]:
        """Use the English names of the board, fasteners, and parts they secure."""
        fasteners = self.parts.fasteners()
        wanted = dict.fromkeys([*fasteners, *(part for held in fasteners.values() for part in held)])
        return ["motherboard", *(part.names_en for part in wanted)]

    def object_aliases(self) -> dict[str, str]:
        """Map catalog names and aliases to part type identifiers."""
        aliases: dict[str, str] = {}
        for item in self.parts.types:
            for raw in (item.names_en, item.names_zh, item.names_fr, *item.aliases):
                key = (raw or "").strip()
                if key and key not in aliases:
                    aliases[key] = item.type_id
        return aliases

    def applicability_categories(self) -> tuple[str, ...]:
        """Include the catalog's product categories and part type IDs."""
        return self.parts.product_families + tuple(item.type_id for item in self.parts.types)

    def component_concepts(self) -> Mapping[str, Sequence[str]]:
        """List the concepts that identify each applicable product or part type."""
        mapping: dict[str, tuple[str, ...]] = {
            board: ("motherboard",) for board in self.parts.product_families
        }
        for item in self.parts.types:
            seen: set[str] = set()
            tokens: list[str] = []
            for raw in (item.names_en, *item.aliases):
                key = raw.strip()
                if key and key not in seen:
                    seen.add(key)
                    tokens.append(key)
            mapping[item.type_id] = tuple(tokens)
        return mapping
