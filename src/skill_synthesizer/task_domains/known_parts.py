from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from skill_format import ActionWord
from skill_format.text_translations import DEFAULT_LANGUAGE, Language


@dataclass(frozen=True)
class PartType:
    type_id: str
    names_zh: str
    names_en: str
    aliases: tuple[str, ...] = ()
    names_fr: str | None = None

    def name_in(self, language: Language) -> str:
        return {"zh-Hant": self.names_zh, "en": self.names_en, "fr": self.names_fr}[language] or self.names_en


@dataclass(frozen=True)
class Motherboard:
    product_model_id: str
    model: str
    aliases: tuple[str, ...] = ()
    family: str = ""
    maker_brand_id: str | None = None
    badge_brand_id: str | None = None
    canonical_brand: str | None = None
    brand_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class KnownParts:
    types: tuple[PartType, ...] = ()
    product_families: tuple[str, ...] = ()
    motherboards: tuple[Motherboard, ...] = ()
    actions: Mapping[str, ActionWord] = field(default_factory=dict)
    holds_type_ids: Mapping[str, Sequence[str]] = field(default_factory=dict)
    language: Language = DEFAULT_LANGUAGE

    def type_id_for(self, text: str) -> str | None:
        wanted = _spelling(text)
        matches = {
            part.type_id
            for part in self.types
            if wanted in map(
                _spelling, (part.type_id, part.names_zh, part.names_en, part.names_fr or "", *part.aliases),
            )
        }
        return matches.pop() if wanted and len(matches) == 1 else None

    def part_ref(self, text: str) -> str:
        """Match a known part type or keep the original name."""
        return self.type_id_for(text) or text.strip()

    def fasteners(self) -> dict[PartType, list[PartType]]:
        """Map fastener types to the part types they secure."""
        known = {part.type_id: part for part in self.types}
        return {
            known[ref]: held for ref, refs in self.holds_type_ids.items()
            if ref in known and (held := [known[target] for target in refs if target in known])
        }


NO_PARTS = KnownParts()


def _spelling(text: str) -> str:
    return " ".join(text.casefold().replace("_", " ").replace("-", " ").split())
