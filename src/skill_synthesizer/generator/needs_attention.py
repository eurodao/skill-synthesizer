from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NotRequired, TypedDict

from skill_format.text_translations import Language, attention_texts

from skill_synthesizer.synthesis_format.synced_demo import DemoProvenance


class AttentionItem(TypedDict):
    step_id: str | None
    field_path: str
    message: str
    translations: NotRequired[dict[str, str]]


def attention(
    step_id: str | None, field_path: str, key: str, language: Language, **slots: object,
) -> AttentionItem:
    message, translations = attention_texts(f"attention.{key}", language, **slots)
    return {
        "step_id": step_id, "field_path": field_path, "message": message,
        "translations": translations,
    }


def find_unclear_places(
    draft: Mapping[str, object], source: DemoProvenance, language: Language,
) -> list[AttentionItem]:
    steps, objects = draft["steps"], draft["objects"]
    products = draft.get("demonstrated_on")
    assert isinstance(steps, list) and isinstance(objects, list)
    assert products is None or isinstance(products, list)
    return [
        *_unclear_steps(steps, language),
        *_unclear_parts(objects, language),
        *_unclear_product(products, source, language),
    ]


def _unclear_steps(steps: Sequence[Mapping[str, object]], language: Language) -> list[AttentionItem]:
    found = []
    for number, step in enumerate(steps):
        if step["action"] is None:
            found.append(attention(str(step["id"]), f"/steps/{number}/action", "action", language))
        if step["target_object_id"] is None:
            found.append(attention(str(step["id"]), f"/steps/{number}/target_object_id", "target", language))
    return found


def _unclear_parts(objects: Sequence[Mapping[str, object]], language: Language) -> list[AttentionItem]:
    return [
        attention(None, f"/objects/{number}", "part_type", language, name=part["name"])
        for number, part in enumerate(objects) if part["type_id"] is None
    ]


def _unclear_product(
    demonstrated_on: Sequence[Mapping[str, object]] | None, source: DemoProvenance, language: Language,
) -> list[AttentionItem]:
    if not demonstrated_on:
        details = ", ".join(filter(None, (source.board_brand, source.board_model, source.product_model_id)))
        return [attention(
            None, "/demonstrated_on", "demo_model", language, suffix=f" ({details})" if details else "",
        )]
    suffix = f" ({source.product_model_id})" if source.product_model_id else ""
    return [
        attention(
            None, f"/demonstrated_on/{number}/product_model_id", "unknown_model", language,
            brand=row["brand"], model=row["model"], suffix=suffix,
        )
        for number, row in enumerate(demonstrated_on)
        if not row.get("product_model_id")
    ]
