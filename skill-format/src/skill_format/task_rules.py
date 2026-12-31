from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

from .terms import ActionResult


class ActionWord(TypedDict):
    definition: str
    result: ActionResult


class TaskRules(TypedDict):
    action_words: Mapping[str, Mapping[str, ActionWord]]
    holds_type_ids: Mapping[str, Sequence[str]]
    safety_rules: Mapping[str, Sequence[Mapping[str, object]]]
    product_categories: Mapping[str, Sequence[str]]
    authorized_approvers: Sequence[str]
