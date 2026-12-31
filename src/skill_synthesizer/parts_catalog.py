from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, Field
from skill_format import TaskRules
from skill_format.terms import ActionResult
from skill_format.text_translations import DEFAULT_LANGUAGE, Language

from skill_synthesizer.task_domains.known_parts import KnownParts, Motherboard, PartType
from skill_synthesizer.task_domains.registry import all_domains, safety_rules_of


class _Action(BaseModel):
    action_id: str = Field(min_length=1)
    definition: str = Field(min_length=1)
    result: ActionResult


class _Part(BaseModel):
    holds_type_ids: tuple[str, ...] | None = None
    type_id: str
    names: dict[str, str]
    aliases: tuple[str, ...] = ()


class _Brand(BaseModel):
    brand_id: str
    canonical: str
    aliases: tuple[str, ...] = ()


class _Catalog(BaseModel):
    language: Language = DEFAULT_LANGUAGE
    actions: tuple[_Action, ...] | None = None
    part_types: list[_Part] = Field(min_length=1)
    motherboards: tuple[Motherboard, ...]
    brands: tuple[_Brand, ...] = ()


def _with_brands(board: Motherboard, brands: dict[str, _Brand]) -> Motherboard:
    ids = (board.badge_brand_id, board.maker_brand_id)
    matches = [brands[key] for key in ids if key and key in brands]
    names = tuple(name for brand in matches for name in (brand.canonical, *brand.aliases))
    return replace(
        board, canonical_brand=matches[0].canonical if matches else None, brand_names=names
    )


def known_parts(data: object = None) -> KnownParts:
    """Load a catalog from a path or a decoded JSON object."""
    if data is None:
        raise ValueError("Supply the parts catalog with --catalog, for example --catalog examples/catalog.json")
    if isinstance(data, Path):
        data = json.loads(data.read_text(encoding="utf-8"))
    catalog = _Catalog.model_validate(data)
    brands = {brand.brand_id: brand for brand in catalog.brands}
    return KnownParts(
        actions={
            action.action_id: {"definition": action.definition, "result": action.result}
            for action in catalog.actions or ()
        },
        holds_type_ids={
            part.type_id: part.holds_type_ids for part in catalog.part_types if part.holds_type_ids is not None
        },
        types=tuple(
            PartType(part.type_id, part.names["zh"], part.names["en"], part.aliases, part.names.get("fr"))
            for part in catalog.part_types
        ),
        product_families=tuple(sorted({b.family for b in catalog.motherboards if b.family})),
        motherboards=tuple(_with_brands(board, brands) for board in catalog.motherboards),
        language=catalog.language,
    )


def task_rules(catalog: object, authorized_approvers: Sequence[str]) -> TaskRules:
    parts = known_parts(catalog)
    domains = [domain.with_parts(parts) for domain in all_domains()]
    return {
        "action_words": {domain.name: domain.action_words() for domain in domains},
        "holds_type_ids": parts.holds_type_ids,
        "product_categories": {domain.name: domain.product_categories() for domain in domains},
        "safety_rules": {domain.name: safety_rules_of(domain) for domain in domains},
        "authorized_approvers": authorized_approvers,
    }
