from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from functools import cache
from typing import TypeGuard, get_args

from jsonschema import Draft202012Validator

from .findings import Finding, ValidationReport
from .schema import document_schema
from .skill_data import SkillData
from .terms import BlockingRelation

SCHEMA_VERSION = "0.3"
BLOCKING_RELATIONS = get_args(BlockingRelation.__value__)
_TIME_FIELDS = frozenset(
    {
        "recorded_at",
        "generated_at",
        "declared_at",
        "confirmed_at",
        "counted_at",
        "measured_at",
        "validated_at",
        "at",
    }
)


def skill_schema() -> dict[str, object]:
    schema = document_schema(SkillData, "SkillSpec", {
        "Source": "provenance",
        "Predicate": "predicate",
        "Adjustable": "parameterDef",
        "Parameters": "parameterBlock",
        "Variation": "variation",
        "SkillObject": "skillObject",
        "Grounding": "objectGrounding",
        "Applicability": "applicability",
        "DemonstratedOn": "demonstratedOn",
        "Reference": "reference",
        "SkillStep": "step",
        "ReviewData": "review",
        "Postcondition": "postcondition",
        "DraftCount": "releaseCount",
    })
    schema["$id"] = f"https://eurodao.com/schemas/skillspec/{SCHEMA_VERSION}/skill_spec.schema.json"
    schema["description"] = "Skill specification used during synthesis, review, and approval."
    definitions = schema["$defs"]
    assert isinstance(definitions, dict)
    definitions["provenance"]["properties"]["learning_mode"].pop("type")
    origin = definitions["demonstratedOn"]["items"]["properties"]["demos"]["items"]["properties"][
        "origin"
    ]
    origin["enum"] = [origin.pop("const")]
    return schema


@cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(skill_schema())


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def valid_skill(skill: object, problems: list[Finding]) -> TypeGuard[SkillData]:
    """Validate the original values. Serializing validated values can change 40 to 40.0."""
    if not _matches_schema(skill, problems):
        return False
    problems.extend(_unreadable_times(skill, ""))
    problems.extend(_repeated_ids(skill))
    problems.extend(_unresolved_ids(skill))
    problems.extend(_reversed_ranges(skill))
    return not problems


def _matches_schema(skill: object, problems: list[Finding]) -> TypeGuard[SkillData]:
    problems.extend(
        Finding(pointer=_pointer(error.absolute_path), message=error.message)
        for error in sorted(
            _validator().iter_errors(skill), key=lambda e: list(map(str, e.absolute_path))
        )
    )
    return not problems


def find_format_problems(skill: object) -> list[Finding]:
    problems: list[Finding] = []
    valid_skill(skill, problems)
    return problems


def _pointer(path: Iterable[object]) -> str:
    return "".join(f"/{str(part).replace('~', '~0').replace('/', '~1')}" for part in path)


def _unreadable_times(node: object, pointer: str) -> Iterator[Finding]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            path = f"{pointer}/{key}"
            if key in _TIME_FIELDS and isinstance(value, str) and parse_time(value) is None:
                yield Finding(
                    pointer=path,
                    message=f"{value!r} is not a time with a time zone, "
                    "such as 2026-01-31T08:00:00Z",
                )
            else:
                yield from _unreadable_times(value, path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _unreadable_times(value, f"{pointer}/{index}")


def _repeated_ids(skill: SkillData) -> Iterator[Finding]:
    groups: tuple[tuple[str, Iterable[Mapping[str, object]]], ...] = (
        ("steps", skill["steps"]),
        ("objects", skill["objects"]),
        ("references", skill.get("references", [])),
    )
    for name, rows in groups:
        seen: set[object] = set()
        for index, row in enumerate(rows):
            if row["id"] in seen:
                yield Finding(
                    pointer=f"/{name}/{index}/id", message=f"the id {row['id']!r} is used twice"
                )
            seen.add(row["id"])
    counted: set[str] = set()
    for index, count in enumerate(skill.get("release_counts", [])):
        if count["object_id"] in counted:
            yield Finding(
                pointer=f"/release_counts/{index}/object_id",
                message=f"{count['object_id']!r} is counted twice",
            )
        counted.add(count["object_id"])


def _unresolved_ids(skill: SkillData) -> Iterator[Finding]:
    objects = {row["id"] for row in skill["objects"]}
    steps = {row["id"] for row in skill["steps"]}
    references = {row["id"] for row in skill.get("references", [])}
    for index, step in enumerate(skill["steps"]):
        target = step["target_object_id"]
        if target is not None and target not in objects:
            yield Finding(
                pointer=f"/steps/{index}/target_object_id",
                message=f"{target!r} is not in the list of objects",
            )
        for number, reference in enumerate(step.get("references", [])):
            if reference not in references:
                yield Finding(
                    pointer=f"/steps/{index}/references/{number}",
                    message=f"{reference!r} is not in the list of references",
                )
    for index, row in enumerate(skill.get("references", [])):
        if "step_id" in row and row["step_id"] not in steps:
            yield Finding(
                pointer=f"/references/{index}/step_id",
                message=f"{row['step_id']!r} is not a step in this skill",
            )
    for index, count in enumerate(skill.get("release_counts", [])):
        if count["object_id"] not in objects:
            yield Finding(
                pointer=f"/release_counts/{index}/object_id",
                message=f"{count['object_id']!r} is not in the list of objects",
            )


def _reversed_ranges(skill: SkillData) -> Iterator[Finding]:
    for index, step in enumerate(skill["steps"]):
        video = step["video_range"]
        if video["start_ms"] >= video["end_ms"]:
            yield Finding(
                pointer=f"/steps/{index}/video_range",
                message="the video range must end after it starts",
            )


def validate_skill_format(skill: object) -> ValidationReport:
    problems = find_format_problems(skill)
    return ValidationReport(ok=not problems, errors=problems)
