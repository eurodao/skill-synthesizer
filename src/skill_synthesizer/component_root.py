"""Evidence-independent component concept comparison; evidence gates remain local. """

from __future__ import annotations

import re
from collections.abc import Sequence, Set


def concept_token(value: object) -> str | None:
    if not isinstance(value, str) or not value or not value.isascii():
        return None
    token = re.sub(r"[\s\-]+", "_", value.strip().casefold())
    return token if re.fullmatch(r"[a-z0-9_]+", token) else None


def component_concept_tokens(
    concept: str | Sequence[str] | None, category: str | None = None,
) -> frozenset[str]:
    """Accept the mapped concept spellings and category; an absent mapping never admits a root."""
    values: tuple[str | None, ...]
    if concept is None or isinstance(concept, str):
        values = (concept,)
    else:
        values = tuple(concept)
    tokens = {token for value in values if (token := concept_token(value))}
    if not tokens:
        return frozenset()
    category_token = concept_token(category)
    if category_token is not None:
        tokens.add(category_token)
    return frozenset(tokens)


def matches_component_concept(
    object_ref: str, accepted_tokens: Set[str], *, name: str | None = None,
) -> bool:
    """Match the component's reference or name against its catalog aliases."""
    return concept_token(object_ref) in accepted_tokens or concept_token(name) in accepted_tokens
